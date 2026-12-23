//! OpenAI-compatible HTTP wire types for models, chat completions, embeddings, images, and speech.
//!
//! Request structs use `#[serde(deny_unknown_fields)]` so unsupported parameters fail fast with a
//! `400` instead of being silently ignored. Known unsupported OpenAI chat parameters (`logit_bias`,
//! `frequency_penalty`, `presence_penalty`, `logprobs`, `top_logprobs`) are modeled explicitly so
//! the server can validate and reject them with targeted error messages.

use serde::{Deserialize, Serialize};
use serde_json::Value;

/// One model entry returned by `GET /v1/models` and `GET /v1/models/{id}`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelObject {
    pub id: String,
    pub object: String,
    pub created: u64,
    pub owned_by: String,
}

impl ModelObject {
    pub fn new(id: impl Into<String>, created: u64, owned_by: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            object: "model".to_owned(),
            created,
            owned_by: owned_by.into(),
        }
    }
}

/// The response to `GET /v1/models`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelList {
    pub object: String,
    pub data: Vec<ModelObject>,
}

impl ModelList {
    pub fn new(data: Vec<ModelObject>) -> Self {
        Self {
            object: "list".to_owned(),
            data,
        }
    }
}

/// The body of `POST /v1/chat/completions`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ChatCompletionRequest {
    pub model: String,
    pub messages: Vec<ChatMessage>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_completion_tokens: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stream: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stream_options: Option<StreamOptions>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "deserialize_stop_sequence"
    )]
    pub stop: Option<StopSequence>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tools: Option<Vec<ChatTool>>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "deserialize_tool_choice"
    )]
    pub tool_choice: Option<ToolChoice>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_effort: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub user: Option<String>,
    // Accepted at decode time so the server can reject unsupported options with clear 400 errors.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub logit_bias: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frequency_penalty: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub presence_penalty: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub logprobs: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_logprobs: Option<u32>,
}

/// One stop string or a list of stop strings.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum StopSequence {
    Single(String),
    Many(Vec<String>),
}

fn deserialize_stop_sequence<'de, D: serde::Deserializer<'de>>(de: D) -> Result<Option<StopSequence>, D::Error> {
    match Value::deserialize(de)? {
        Value::Null => Ok(None),
        Value::String(s) => Ok(Some(StopSequence::Single(s))),
        Value::Array(items) => items
            .into_iter()
            .map(|v| match v {
                Value::String(s) => Ok(s),
                _ => Err(serde::de::Error::custom(
                    "invalid field `stop`: expected a string or array of strings",
                )),
            })
            .collect::<Result<Vec<_>, _>>()
            .map(|many| Some(StopSequence::Many(many))),
        _ => Err(serde::de::Error::custom(
            "invalid field `stop`: expected a string or array of strings",
        )),
    }
}

/// Streaming options for `POST /v1/chat/completions`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StreamOptions {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub include_usage: Option<bool>,
}

/// The role of a chat message.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ChatRole {
    System,
    Developer,
    User,
    Assistant,
    Tool,
}

/// One message in a chat completion request.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ChatMessage {
    pub role: ChatRole,
    #[serde(default, deserialize_with = "deserialize_chat_content")]
    pub content: ChatContent,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ChatToolCall>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
}

/// The content of a chat message: plain text, ordered multimodal parts, or `null`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ChatContent {
    Text(String),
    Parts(Vec<ChatContentPart>),
    #[default]
    Null,
}

fn deserialize_chat_content<'de, D: serde::Deserializer<'de>>(de: D) -> Result<ChatContent, D::Error> {
    match Value::deserialize(de)? {
        Value::Null => Ok(ChatContent::Null),
        Value::String(s) => Ok(ChatContent::Text(s)),
        Value::Array(items) => items
            .into_iter()
            .map(serde_json::from_value::<ChatContentPart>)
            .collect::<Result<Vec<_>, _>>()
            .map(ChatContent::Parts)
            .map_err(|_| {
                // Do not embed serde_json's raw error: phrases like "missing field `" would
                // match first in `error::decode_param` and misreport the inner part field.
                serde::de::Error::custom("invalid field `content`: expected a string, array of content parts, or null")
            }),
        _ => Err(serde::de::Error::custom(
            "invalid field `content`: expected a string, array of content parts, or null",
        )),
    }
}

/// One ordered content part inside a multimodal chat message.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ChatContentPart {
    Text { text: String },
    ImageUrl { image_url: ImageUrl },
    InputAudio { input_audio: InputAudio },
}

/// Image URL or data URI carried by an `image_url` content part.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ImageUrl {
    pub url: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
}

/// Base64-encoded audio payload carried by an `input_audio` content part.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InputAudio {
    pub data: String,
    pub format: String,
}

/// A tool declaration in a chat completion request.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ChatTool {
    pub r#type: String,
    pub function: ChatFunctionDef,
}

/// A function tool definition.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ChatFunctionDef {
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parameters: Option<Value>,
}

/// Tool choice mode string (such as `"auto"` or `"none"`) or explicit selector object.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ToolChoice {
    Mode(String),
    Object(Value),
}

fn deserialize_tool_choice<'de, D: serde::Deserializer<'de>>(de: D) -> Result<Option<ToolChoice>, D::Error> {
    match Value::deserialize(de)? {
        Value::Null => Ok(None),
        Value::String(s) => Ok(Some(ToolChoice::Mode(s))),
        obj @ Value::Object(_) => Ok(Some(ToolChoice::Object(obj))),
        _ => Err(serde::de::Error::custom(
            "invalid field `tool_choice`: expected a string or object",
        )),
    }
}

/// The response to a non-streaming `POST /v1/chat/completions`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ChatCompletionResponse {
    pub id: String,
    pub object: String,
    pub created: u64,
    pub model: String,
    pub choices: Vec<ChatChoice>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub usage: Option<ChatUsage>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub system_fingerprint: Option<String>,
}

/// One completion choice in a non-streaming chat response.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ChatChoice {
    pub index: u32,
    pub message: ChatResponseMessage,
    #[serde(default)]
    pub finish_reason: Option<String>,
}

/// The assistant message returned in a chat completion response.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChatResponseMessage {
    pub role: ChatRole,
    #[serde(default)]
    pub content: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ChatToolCall>>,
}

/// A tool call emitted by the assistant.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChatToolCall {
    pub id: String,
    pub r#type: String,
    pub function: ChatFunctionCall,
}

/// The function name and JSON-encoded argument string of a tool call.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChatFunctionCall {
    pub name: String,
    pub arguments: String,
}

/// Token counts reported in a chat completion response or final stream chunk.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChatUsage {
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub total_tokens: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub completion_tokens_details: Option<CompletionTokensDetails>,
}

/// Breakdown of completion token usage.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompletionTokensDetails {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_tokens: Option<u64>,
}

/// One server-sent event chunk of a streaming `POST /v1/chat/completions`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ChatCompletionChunk {
    pub id: String,
    pub object: String,
    pub created: u64,
    pub model: String,
    pub choices: Vec<ChatChunkChoice>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub usage: Option<ChatUsage>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub system_fingerprint: Option<String>,
}

/// One choice delta inside a streaming chat completion chunk.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ChatChunkChoice {
    pub index: u32,
    pub delta: ChatDelta,
    #[serde(default)]
    pub finish_reason: Option<String>,
}

/// Incremental fields emitted in a streaming chat completion chunk.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChatDelta {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub role: Option<ChatRole>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ChatDeltaToolCall>>,
}

/// Incremental tool call emitted in a streaming chat completion chunk.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChatDeltaToolCall {
    pub index: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub r#type: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub function: Option<ChatDeltaFunction>,
}

/// Incremental function name and arguments inside a streaming tool call delta.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChatDeltaFunction {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub arguments: Option<String>,
}

/// One input string or a list of input strings for `POST /v1/embeddings`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum OpenAiEmbeddingInput {
    Single(String),
    Many(Vec<String>),
}

fn deserialize_embedding_input<'de, D: serde::Deserializer<'de>>(de: D) -> Result<OpenAiEmbeddingInput, D::Error> {
    match Value::deserialize(de)? {
        Value::String(s) => Ok(OpenAiEmbeddingInput::Single(s)),
        Value::Array(items) => items
            .into_iter()
            .map(|v| match v {
                Value::String(s) => Ok(s),
                _ => Err(serde::de::Error::custom(
                    "invalid field `input`: expected a string or array of strings",
                )),
            })
            .collect::<Result<Vec<_>, _>>()
            .map(OpenAiEmbeddingInput::Many),
        _ => Err(serde::de::Error::custom(
            "invalid field `input`: expected a string or array of strings",
        )),
    }
}

/// The body of `POST /v1/embeddings`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OpenAiEmbeddingsRequest {
    pub model: String,
    #[serde(deserialize_with = "deserialize_embedding_input")]
    pub input: OpenAiEmbeddingInput,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dimensions: Option<u32>,
    /// `"float"` or `"base64"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub encoding_format: Option<String>,
    /// Nagaya extension: optional task name (such as `"query"` or `"document"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub task: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub user: Option<String>,
}

/// An embedding vector encoded either as floats or base64 little-endian IEEE 754 `f32` bytes.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum OpenAiEmbeddingVector {
    Float(Vec<f32>),
    Base64(String),
}

/// One embedding item returned by `POST /v1/embeddings`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct OpenAiEmbeddingData {
    pub object: String,
    pub embedding: OpenAiEmbeddingVector,
    pub index: usize,
}

/// Token usage reported by `POST /v1/embeddings`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct OpenAiEmbeddingUsage {
    pub prompt_tokens: u64,
    pub total_tokens: u64,
}

/// The response to `POST /v1/embeddings`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct OpenAiEmbeddingsResponse {
    pub object: String,
    pub data: Vec<OpenAiEmbeddingData>,
    pub model: String,
    pub usage: OpenAiEmbeddingUsage,
}

/// The body of `POST /v1/images/generations`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ImageGenerationRequest {
    pub model: String,
    pub prompt: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub size: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub response_format: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub steps: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cfg_scale: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub negative_prompt: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub user: Option<String>,
}

/// The JSON body of `POST /v1/images/edits`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ImageEditRequest {
    pub model: String,
    pub prompt: String,
    pub image: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mask: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub size: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub response_format: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub steps: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub strength: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cfg_scale: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub negative_prompt: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub user: Option<String>,
}

/// One generated or edited image object.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ImageObject {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub b64_json: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub url: Option<String>,
}

/// The response to `POST /v1/images/generations` and `POST /v1/images/edits`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ImagesResponse {
    pub created: u64,
    pub data: Vec<ImageObject>,
}

/// The body of `POST /v1/audio/speech`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AudioSpeechRequest {
    pub model: String,
    pub input: String,
    pub voice: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub instructions: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub response_format: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub language: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub speed: Option<f64>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn model_list_round_trips() {
        let list = ModelList::new(vec![ModelObject::new("qwen-3.8", 1_700_000_000, "nagaya")]);
        let value = serde_json::to_value(&list).unwrap();
        assert_eq!(
            value,
            json!({
                "object": "list",
                "data": [{
                    "id": "qwen-3.8",
                    "object": "model",
                    "created": 1_700_000_000,
                    "owned_by": "nagaya"
                }]
            })
        );
        let back: ModelList = serde_json::from_value(value).unwrap();
        assert_eq!(back, list);
    }

    #[test]
    fn chat_request_round_trips_tools_reasoning_and_multimodal_parts() {
        let value = json!({
            "model": "gemma-4",
            "messages": [
                {"role": "developer", "content": "Be concise."},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Describe these."},
                        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA==", "detail": "low"}},
                        {"type": "input_audio", "input_audio": {"data": "AAAA", "format": "wav"}}
                    ]
                },
                {
                    "role": "assistant",
                    "content": null,
                    "reasoning_content": "I should call the lookup tool.",
                    "tool_calls": [{
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "lookup", "arguments": "{\"q\":\"x\"}"}
                    }]
                },
                {
                    "role": "tool",
                    "tool_call_id": "call_1",
                    "content": "{\"ok\":true}"
                }
            ],
            "max_completion_tokens": 256,
            "temperature": 0.0,
            "stop": ["\n\n", "END"],
            "stream": true,
            "stream_options": {"include_usage": true},
            "tools": [{
                "type": "function",
                "function": {
                    "name": "lookup",
                    "description": "Look up a key",
                    "parameters": {"type": "object", "properties": {"q": {"type": "string"}}}
                }
            }],
            "tool_choice": {"type": "function", "function": {"name": "lookup"}},
            "reasoning_effort": "medium",
            "logit_bias": {"42": 1.0},
            "frequency_penalty": 0.1,
            "presence_penalty": 0.2,
            "logprobs": true,
            "top_logprobs": 5
        });
        let req: ChatCompletionRequest = serde_json::from_value(value.clone()).unwrap();
        assert_eq!(serde_json::to_value(&req).unwrap(), value);
        assert_eq!(req.stop, Some(StopSequence::Many(vec!["\n\n".into(), "END".into()])));
        assert_eq!(req.messages[2].content, ChatContent::Null);
        assert!(matches!(req.tool_choice, Some(ToolChoice::Object(_))));
    }

    #[test]
    fn chat_request_rejects_unknown_fields_and_accepts_omitted_content() {
        let bad = json!({"model": "m", "messages": [], "unknown_opt": 1});
        assert!(serde_json::from_value::<ChatCompletionRequest>(bad).is_err());

        let msg: ChatMessage = serde_json::from_value(json!({
            "role": "assistant",
            "tool_calls": [{
                "id": "call_1",
                "type": "function",
                "function": {"name": "ping", "arguments": "{}"}
            }]
        }))
        .unwrap();
        assert_eq!(msg.content, ChatContent::Null);

        let single_stop: ChatCompletionRequest = serde_json::from_value(json!({
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
            "stop": "DONE",
            "tool_choice": "auto"
        }))
        .unwrap();
        assert_eq!(single_stop.stop, Some(StopSequence::Single("DONE".into())));
        assert_eq!(single_stop.tool_choice, Some(ToolChoice::Mode("auto".into())));
    }

    #[test]
    fn chat_response_and_chunk_round_trip() {
        let resp_val = json!({
            "id": "chatcmpl-1",
            "object": "chat.completion",
            "created": 1_700_000_001,
            "model": "gemma-4",
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "hello",
                    "reasoning_content": "thought"
                },
                "finish_reason": "stop"
            }],
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": 5,
                "total_tokens": 15,
                "completion_tokens_details": {"reasoning_tokens": 3}
            }
        });
        let resp: ChatCompletionResponse = serde_json::from_value(resp_val.clone()).unwrap();
        assert_eq!(serde_json::to_value(&resp).unwrap(), resp_val);

        let chunk_val = json!({
            "id": "chatcmpl-1",
            "object": "chat.completion.chunk",
            "created": 1_700_000_001,
            "model": "gemma-4",
            "choices": [{
                "index": 0,
                "delta": {
                    "role": "assistant",
                    "tool_calls": [{
                        "index": 0,
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "lookup", "arguments": "{\"q\":"}
                    }]
                },
                "finish_reason": null
            }]
        });
        let chunk: ChatCompletionChunk = serde_json::from_value(chunk_val.clone()).unwrap();
        assert_eq!(serde_json::to_value(&chunk).unwrap(), chunk_val);
    }

    #[test]
    fn embeddings_round_trip_single_many_float_and_base64() {
        let req_single = json!({
            "model": "embeddinggemma-2",
            "input": "hello",
            "dimensions": 256,
            "encoding_format": "float",
            "task": "query"
        });
        let parsed: OpenAiEmbeddingsRequest = serde_json::from_value(req_single.clone()).unwrap();
        assert_eq!(serde_json::to_value(&parsed).unwrap(), req_single);

        let req_many = json!({
            "model": "embeddinggemma-2",
            "input": ["a", "b"],
            "encoding_format": "base64"
        });
        let parsed_many: OpenAiEmbeddingsRequest = serde_json::from_value(req_many.clone()).unwrap();
        assert_eq!(serde_json::to_value(&parsed_many).unwrap(), req_many);

        let resp_val = json!({
            "object": "list",
            "model": "embeddinggemma-2",
            "data": [
                {"object": "embedding", "index": 0, "embedding": [0.25, -0.5]},
                {"object": "embedding", "index": 1, "embedding": "AAAA"}
            ],
            "usage": {"prompt_tokens": 4, "total_tokens": 4}
        });
        let resp: OpenAiEmbeddingsResponse = serde_json::from_value(resp_val.clone()).unwrap();
        assert_eq!(serde_json::to_value(&resp).unwrap(), resp_val);
    }

    #[test]
    fn images_and_audio_speech_round_trip() {
        let gen_val = json!({
            "model": "sdxl",
            "prompt": "a red lantern",
            "n": 2,
            "size": "1024x1024",
            "response_format": "b64_json",
            "seed": 42,
            "steps": 20,
            "cfg_scale": 7.5,
            "negative_prompt": "blurry"
        });
        let gen_req: ImageGenerationRequest = serde_json::from_value(gen_val.clone()).unwrap();
        assert_eq!(serde_json::to_value(&gen_req).unwrap(), gen_val);

        let edit_val = json!({
            "model": "qwen-image-21",
            "prompt": "make it night",
            "image": "data:image/png;base64,AA==",
            "mask": "data:image/png;base64,BB==",
            "strength": 0.65
        });
        let edit_req: ImageEditRequest = serde_json::from_value(edit_val.clone()).unwrap();
        assert_eq!(serde_json::to_value(&edit_req).unwrap(), edit_val);

        let img_resp_val = json!({
            "created": 1_700_000_002,
            "data": [{"b64_json": "AA=="}, {"url": "https://example.invalid/img.png"}]
        });
        let img_resp: ImagesResponse = serde_json::from_value(img_resp_val.clone()).unwrap();
        assert_eq!(serde_json::to_value(&img_resp).unwrap(), img_resp_val);

        let speech_val = json!({
            "model": "qwen3-tts",
            "input": "Hello world.",
            "voice": "default",
            "instructions": "calm",
            "response_format": "wav",
            "language": "en",
            "seed": 7,
            "temperature": 0.7,
            "speed": 1.0
        });
        let speech_req: AudioSpeechRequest = serde_json::from_value(speech_val.clone()).unwrap();
        assert_eq!(serde_json::to_value(&speech_req).unwrap(), speech_val);
    }

    #[test]
    fn invalid_untagged_fields_report_decode_param() {
        use crate::error::decode_param;

        let err = serde_json::from_value::<OpenAiEmbeddingsRequest>(json!({
            "model": "embeddinggemma-2",
            "input": [1, 2, 3]
        }))
        .unwrap_err();
        assert_eq!(decode_param(&err.to_string()).as_deref(), Some("input"), "{err}");
        assert_eq!(
            err.to_string(),
            "invalid field `input`: expected a string or array of strings"
        );

        let err = serde_json::from_value::<OpenAiEmbeddingsRequest>(json!({
            "model": "embeddinggemma-2",
            "input": 42
        }))
        .unwrap_err();
        assert_eq!(decode_param(&err.to_string()).as_deref(), Some("input"), "{err}");

        let err = serde_json::from_value::<ChatCompletionRequest>(json!({
            "model": "m",
            "messages": [],
            "stop": 42
        }))
        .unwrap_err();
        assert_eq!(decode_param(&err.to_string()).as_deref(), Some("stop"), "{err}");
        assert_eq!(
            err.to_string(),
            "invalid field `stop`: expected a string or array of strings"
        );

        let err = serde_json::from_value::<ChatCompletionRequest>(json!({
            "model": "m",
            "messages": [],
            "stop": [1, "END"]
        }))
        .unwrap_err();
        assert_eq!(decode_param(&err.to_string()).as_deref(), Some("stop"), "{err}");

        let err = serde_json::from_value::<ChatCompletionRequest>(json!({
            "model": "m",
            "messages": [],
            "tool_choice": 42
        }))
        .unwrap_err();
        assert_eq!(decode_param(&err.to_string()).as_deref(), Some("tool_choice"), "{err}");
        assert_eq!(
            err.to_string(),
            "invalid field `tool_choice`: expected a string or object"
        );

        let err = serde_json::from_value::<ChatMessage>(json!({
            "role": "user",
            "content": 42
        }))
        .unwrap_err();
        assert_eq!(decode_param(&err.to_string()).as_deref(), Some("content"), "{err}");
        assert_eq!(
            err.to_string(),
            "invalid field `content`: expected a string, array of content parts, or null"
        );

        let err = serde_json::from_value::<ChatMessage>(json!({
            "role": "user",
            "content": [{"type": "text", "text": 42}]
        }))
        .unwrap_err();
        assert_eq!(decode_param(&err.to_string()).as_deref(), Some("content"), "{err}");

        let nulls: ChatCompletionRequest = serde_json::from_value(json!({
            "model": "m",
            "messages": [{"role": "user", "content": null}],
            "stop": null,
            "tool_choice": null
        }))
        .unwrap();
        assert_eq!(nulls.stop, None);
        assert_eq!(nulls.tool_choice, None);
        assert_eq!(nulls.messages[0].content, ChatContent::Null);
    }
}
