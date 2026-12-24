//! Typed HTTP and SSE client for the Nagaya native (`/v1/nagaya/*`) and OpenAI-compatible
//! (`/v1/*`) APIs.

// `ClientError::Api` keeps `ErrorDetail` unboxed to preserve the public enum shape.
#![allow(clippy::result_large_err)]

mod sse;
mod transport;

use std::pin::Pin;
use std::time::Duration;

use bytes::Bytes;
use futures_util::Stream;
use http::Method;
use nagaya_api::context::{Context, ContextBuild, ContextBuilt};
use nagaya_api::control::{ControlVectorRequest, ControlVectorResponse};
use nagaya_api::decision::{DecisionRequest, DecisionResponse};
use nagaya_api::embeddings::{EmbeddingsRequest, EmbeddingsResponse};
use nagaya_api::error::ErrorDetail;
use nagaya_api::ext::{
    BeatsReply, BeatsRequest, CartridgeExportRequest, CartridgeExported, ClusterReply, ComposeRequest, Composed,
    DetokenizeRequest, Detokenized, DeviceBusy, LoadBody, ProjectRequest, Projected, RenderRequest, Rendered,
    TokenizeRequest, Tokenized,
};
use nagaya_api::generation::{GenerationDone, GenerationRequest, StreamEvent};
use nagaya_api::identity::ServerIdentity;
use nagaya_api::ids::{ContextId, TRACEPARENT_HEADER};
use nagaya_api::objects::{KeepSet, KeepsPut, KeepsPutResult, ObjectPut};
use nagaya_api::openai::{
    AudioSpeechRequest, ChatCompletionChunk, ChatCompletionRequest, ChatCompletionResponse, ImageEditRequest,
    ImageGenerationRequest, ImagesResponse, ModelList, ModelObject, OpenAiEmbeddingsRequest, OpenAiEmbeddingsResponse,
};
use nagaya_api::pins::{PinSet, PinsPut, PinsPutResult, SnapshotDetail};
use nagaya_api::reads::{ReadsRequest, ReadsResponse};
use nagaya_api::spec::HeldSpec;
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::transport::{ParsedBase, RawRequest, Transport, build_query, encode_segment, json_body, stream_body};

const JSON_MIME: &str = "application/json";

/// Boxed stream of decoded SSE events.
pub type EventStream<T> = Pin<Box<dyn Stream<Item = Result<T, ClientError>> + Send>>;

/// Errors returned by [`Client`].
#[derive(Debug, thiserror::Error)]
pub enum ClientError {
    /// The configured base URL or a request URI is invalid.
    #[error("invalid URL: {0}")]
    InvalidUrl(String),
    /// Client-side request or header validation failed before sending.
    #[error("invalid request: {0}")]
    InvalidRequest(String),
    /// A request or SSE stream read exceeded its configured timeout.
    #[error("request timed out")]
    Timeout,
    /// Connecting to the server failed or timed out.
    #[error("connect failed: {0}")]
    Connect(String),
    /// Sending the request or reading the response failed.
    #[error("transport error: {0}")]
    Transport(String),
    /// An SSE stream ended mid-line, mid-event, or before its terminal event.
    #[error("stream truncated: {0}")]
    Truncated(String),
    /// Decoding a response body, status, header, or SSE event failed.
    #[error("decode error ({what}): {message}")]
    Decode {
        what: &'static str,
        message: String,
        body: String,
    },
    /// The server returned a non-2xx HTTP status with a decoded Nagaya API error payload.
    #[error("API error {status} ({:?}): {}", error.r#type, error.message)]
    Api {
        status: u16,
        request_id: Option<String>,
        retry_after: Option<Duration>,
        body: String,
        error: ErrorDetail,
    },
    /// The server returned a non-2xx HTTP status whose body was not a Nagaya `ErrorBody`.
    #[error("HTTP error {status}: {body}")]
    HttpStatus {
        status: u16,
        request_id: Option<String>,
        retry_after: Option<Duration>,
        body: String,
    },
}

/// Response metadata from `HEAD /v1/nagaya/objects/{id}`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ObjectHead {
    pub mime: String,
    pub bytes: u64,
    pub accept_ranges: Option<String>,
    pub request_id: Option<String>,
}

/// Response bytes and headers from `GET /v1/nagaya/objects/{id}`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ObjectBytes {
    pub status: u16,
    pub mime: String,
    pub bytes: Bytes,
    pub content_range: Option<String>,
    pub accept_ranges: Option<String>,
    pub request_id: Option<String>,
}

/// Raw audio response from `POST /v1/audio/speech`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AudioSpeechResponse {
    pub content_type: Option<String>,
    pub bytes: Bytes,
    pub request_id: Option<String>,
}

/// Response from `GET /v1/nagaya/contexts/{id}`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ContextRecord {
    pub id: ContextId,
    pub context: Context,
}

/// Response from `GET /v1/nagaya/specs`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SpecList {
    pub specs: Vec<HeldSpec>,
}

/// Typed HTTP/1.1 client for a Nagaya server.
#[derive(Clone, Debug)]
pub struct Client {
    base: ParsedBase,
    connect_timeout: Duration,
    request_timeout: Option<Duration>,
    sse_idle_timeout: Option<Duration>,
    headers: Vec<(String, String)>,
}

impl Client {
    /// Construct a client targeting `base_url` (for example `http://127.0.0.1:8080`).
    pub fn new(base_url: impl AsRef<str>) -> Result<Self, ClientError> {
        let base = ParsedBase::parse(base_url.as_ref())?;
        Ok(Self {
            base,
            connect_timeout: Duration::from_secs(10),
            request_timeout: None,
            sse_idle_timeout: None,
            headers: Vec::new(),
        })
    }

    /// Set the TCP connect timeout for requests made by this client.
    pub fn with_connect_timeout(mut self, timeout: Duration) -> Self {
        self.connect_timeout = timeout;
        self
    }

    /// Set an end-to-end timeout for non-streaming requests (and fallback idle timeout for SSE).
    pub fn with_request_timeout(mut self, timeout: Duration) -> Self {
        self.request_timeout = Some(timeout);
        self
    }

    /// Set the idle timeout bounding SSE response headers and each chunk read.
    pub fn with_sse_idle_timeout(mut self, idle: Duration) -> Self {
        self.sse_idle_timeout = Some(idle);
        self
    }

    /// Attach a custom header to every request, replacing any earlier header with the same name
    /// (case-insensitively). Per-request explicit headers such as `put_object` `content-type` win.
    pub fn with_header(self, name: impl Into<String>, value: impl Into<String>) -> Self {
        self.with_headers([(name.into(), value.into())])
    }

    /// Attach custom headers to every request, replacing earlier headers of the same name
    /// (case-insensitively). Per-request explicit headers win.
    pub fn with_headers<I, K, V>(mut self, headers: I) -> Self
    where
        I: IntoIterator<Item = (K, V)>,
        K: Into<String>,
        V: Into<String>,
    {
        for (name, value) in headers {
            let name = name.into();
            let value = value.into();
            self.headers
                .retain(|(existing, _)| !existing.eq_ignore_ascii_case(&name));
            self.headers.push((name, value));
        }
        self
    }

    /// Attach a W3C `traceparent` header to every request made by this client.
    pub fn with_traceparent(self, traceparent: impl Into<String>) -> Self {
        self.with_header(TRACEPARENT_HEADER, traceparent)
    }

    /// Configured base URL without a trailing slash.
    pub fn base_url(&self) -> &str {
        self.base.as_str()
    }

    /// Configured TCP connect timeout.
    pub fn connect_timeout(&self) -> Duration {
        self.connect_timeout
    }

    /// Configured request timeout for non-streaming calls, if any.
    pub fn request_timeout(&self) -> Option<Duration> {
        self.request_timeout
    }

    /// Configured SSE idle timeout, if any.
    pub fn sse_idle_timeout(&self) -> Option<Duration> {
        self.sse_idle_timeout
    }

    /// Configured `traceparent` header, if any.
    pub fn traceparent(&self) -> Option<&str> {
        self.headers
            .iter()
            .find(|(name, _)| name.eq_ignore_ascii_case(TRACEPARENT_HEADER))
            .map(|(_, value)| value.as_str())
    }

    fn transport(&self) -> Transport<'_> {
        Transport {
            base: &self.base,
            connect_timeout: self.connect_timeout,
            request_timeout: self.request_timeout,
            sse_idle_timeout: self.sse_idle_timeout,
            headers: &self.headers,
        }
    }

    async fn get_json<T: DeserializeOwned>(&self, path: &str, query: Option<&str>) -> Result<T, ClientError> {
        let mut req = RawRequest::empty(Method::GET, path);
        req.query = query;
        self.transport().json(req).await
    }

    async fn post_json<B: Serialize, T: DeserializeOwned>(&self, path: &str, body: &B) -> Result<T, ClientError> {
        let bytes = json_body(body)?;
        let req = RawRequest::json(Method::POST, path, bytes);
        self.transport().json(req).await
    }

    async fn put_json<B: Serialize, T: DeserializeOwned>(
        &self,
        path: &str,
        query: Option<&str>,
        body: &B,
        expect_status: &'static [u16],
    ) -> Result<T, ClientError> {
        let bytes = json_body(body)?;
        let mut req = RawRequest::json(Method::PUT, path, bytes);
        req.query = query;
        req.expect_status = expect_status;
        self.transport().json(req).await
    }

    async fn delete_empty(&self, path: &str) -> Result<(), ClientError> {
        let mut req = RawRequest::empty(Method::DELETE, path);
        req.expect_status = &[204];
        self.transport().empty(req).await
    }

    // ---- Native `/v1/nagaya/*` routes

    pub async fn identity(&self) -> Result<ServerIdentity, ClientError> {
        self.get_json("/v1/nagaya/identity", None).await
    }

    pub async fn build_context(&self, req: &ContextBuild) -> Result<ContextBuilt, ClientError> {
        self.post_json("/v1/nagaya/contexts", req).await
    }

    pub async fn get_context(&self, id: &str) -> Result<ContextRecord, ClientError> {
        let path = format!("/v1/nagaya/contexts/{}", encode_segment(id));
        self.get_json(&path, None).await
    }

    pub async fn get_snapshot(&self, id: &str) -> Result<SnapshotDetail, ClientError> {
        let path = format!("/v1/nagaya/snapshots/{}", encode_segment(id));
        self.get_json(&path, None).await
    }

    pub async fn get_pins(&self, owner: &str) -> Result<PinSet, ClientError> {
        let path = format!("/v1/nagaya/pins/{}", encode_segment(owner));
        self.get_json(&path, None).await
    }

    pub async fn put_pins(&self, owner: &str, put: &PinsPut) -> Result<PinsPutResult, ClientError> {
        let path = format!("/v1/nagaya/pins/{}", encode_segment(owner));
        self.put_json(&path, None, put, &[200]).await
    }

    pub async fn delete_pins(&self, owner: &str) -> Result<(), ClientError> {
        let path = format!("/v1/nagaya/pins/{}", encode_segment(owner));
        self.delete_empty(&path).await
    }

    pub async fn list_specs(&self) -> Result<SpecList, ClientError> {
        self.get_json("/v1/nagaya/specs", None).await
    }

    pub async fn create_spec(&self, spec: &Value) -> Result<HeldSpec, ClientError> {
        self.post_json("/v1/nagaya/specs", spec).await
    }

    pub async fn get_spec(&self, spec_id: &str) -> Result<HeldSpec, ClientError> {
        let path = format!("/v1/nagaya/specs/{}", encode_segment(spec_id));
        self.get_json(&path, None).await
    }

    pub async fn delete_spec(&self, spec_id: &str) -> Result<(), ClientError> {
        let path = format!("/v1/nagaya/specs/{}", encode_segment(spec_id));
        self.delete_empty(&path).await
    }

    pub async fn decide(&self, req: &DecisionRequest) -> Result<DecisionResponse, ClientError> {
        self.post_json("/v1/nagaya/decisions", req).await
    }

    pub async fn read(&self, req: &ReadsRequest) -> Result<ReadsResponse, ClientError> {
        self.post_json("/v1/nagaya/reads", req).await
    }

    pub async fn generate(&self, req: &GenerationRequest) -> Result<GenerationDone, ClientError> {
        self.post_json("/v1/nagaya/generations", req).await
    }

    pub async fn generate_stream(&self, req: &GenerationRequest) -> Result<EventStream<StreamEvent>, ClientError> {
        let mut streaming_req = req.clone();
        streaming_req.stream = Some(true);
        let bytes = json_body(&streaming_req)?;
        let http_req = RawRequest::json(Method::POST, "/v1/nagaya/generations", bytes);
        let idle = self.sse_idle_timeout.or(self.request_timeout);
        let (_req_id, body) = self.transport().sse_open(http_req).await?;
        Ok(sse::decode_native_sse_stream(body, idle))
    }

    /// Open a native `/v1/nagaya/generations` SSE stream with an explicit per-read idle timeout.
    pub async fn generate_stream_with_idle(
        &self,
        req: &GenerationRequest,
        idle: Duration,
    ) -> Result<EventStream<StreamEvent>, ClientError> {
        self.clone().with_sse_idle_timeout(idle).generate_stream(req).await
    }

    pub async fn embed(&self, req: &EmbeddingsRequest) -> Result<EmbeddingsResponse, ClientError> {
        self.post_json("/v1/nagaya/embeddings", req).await
    }

    pub async fn control_vector(&self, req: &ControlVectorRequest) -> Result<ControlVectorResponse, ClientError> {
        self.post_json("/v1/nagaya/control-vectors", req).await
    }

    pub async fn put_object(&self, id: &str, mime: &str, bytes: Bytes) -> Result<ObjectPut, ClientError> {
        let path = format!("/v1/nagaya/objects/{}", encode_segment(id));
        let mut req = RawRequest::bytes(Method::PUT, &path, mime, bytes);
        req.expect_status = &[200, 201];
        self.transport().json(req).await
    }

    pub async fn put_object_stream<S, E>(
        &self,
        id: &str,
        mime: &str,
        len: Option<u64>,
        stream: S,
    ) -> Result<ObjectPut, ClientError>
    where
        S: Stream<Item = Result<Bytes, E>> + Send + 'static,
        E: std::error::Error + Send + Sync + 'static,
    {
        let path = format!("/v1/nagaya/objects/{}", encode_segment(id));
        let req = RawRequest {
            method: Method::PUT,
            path: &path,
            query: None,
            explicit_content_type: Some(mime),
            default_content_type: None,
            content_length: len,
            range: None,
            expect_status: &[200, 201],
            body: stream_body(stream),
        };
        self.transport().json(req).await
    }

    /// `HEAD /v1/nagaya/objects/{id}`: returns `true` on 200 and `false` on 404.
    pub async fn has_object(&self, id: &str) -> Result<bool, ClientError> {
        let path = format!("/v1/nagaya/objects/{}", encode_segment(id));
        self.transport().has_object(&path).await
    }

    pub async fn head_object(&self, id: &str) -> Result<ObjectHead, ClientError> {
        let path = format!("/v1/nagaya/objects/{}", encode_segment(id));
        self.transport().head_object(&path).await
    }

    pub async fn get_object(&self, id: &str) -> Result<ObjectBytes, ClientError> {
        let path = format!("/v1/nagaya/objects/{}", encode_segment(id));
        self.transport().get_object(&path, None).await
    }

    pub async fn get_object_range(&self, id: &str, range: &str) -> Result<ObjectBytes, ClientError> {
        let path = format!("/v1/nagaya/objects/{}", encode_segment(id));
        self.transport().get_object(&path, Some(range)).await
    }

    pub async fn get_keeps(&self, owner: &str) -> Result<KeepSet, ClientError> {
        let path = format!("/v1/nagaya/keeps/{}", encode_segment(owner));
        self.get_json(&path, None).await
    }

    pub async fn put_keeps(&self, owner: &str, put: &KeepsPut) -> Result<KeepsPutResult, ClientError> {
        let path = format!("/v1/nagaya/keeps/{}", encode_segment(owner));
        self.put_json(&path, None, put, &[200]).await
    }

    pub async fn delete_keeps(&self, owner: &str) -> Result<(), ClientError> {
        let path = format!("/v1/nagaya/keeps/{}", encode_segment(owner));
        self.delete_empty(&path).await
    }

    pub async fn render(&self, req: &RenderRequest) -> Result<Rendered, ClientError> {
        self.post_json("/v1/nagaya/render", req).await
    }

    pub async fn tokenize(&self, req: &TokenizeRequest) -> Result<Tokenized, ClientError> {
        self.post_json("/v1/nagaya/tokenize", req).await
    }

    pub async fn detokenize(&self, req: &DetokenizeRequest) -> Result<Detokenized, ClientError> {
        self.post_json("/v1/nagaya/detokenize", req).await
    }

    pub async fn beats(&self, req: &BeatsRequest) -> Result<BeatsReply, ClientError> {
        self.post_json("/v1/nagaya/analysis/beats", req).await
    }

    pub async fn summarize(&self, req: &Value) -> Result<Value, ClientError> {
        self.post_json("/v1/nagaya/analysis/summarize", req).await
    }

    pub async fn lab_project(&self, req: &ProjectRequest) -> Result<Projected, ClientError> {
        self.post_json("/v1/nagaya/lab/project", req).await
    }

    pub async fn lab_trace(&self, req: &Value) -> Result<Value, ClientError> {
        self.post_json("/v1/nagaya/lab/trace", req).await
    }

    pub async fn lab_ensemble(&self, req: &Value) -> Result<Value, ClientError> {
        self.post_json("/v1/nagaya/lab/ensemble", req).await
    }

    pub async fn lab_compose(&self, req: &ComposeRequest) -> Result<Composed, ClientError> {
        self.post_json("/v1/nagaya/lab/compose", req).await
    }

    pub async fn lab_cartridges(&self, req: &CartridgeExportRequest) -> Result<CartridgeExported, ClientError> {
        self.post_json("/v1/nagaya/lab/cartridges", req).await
    }

    pub async fn cluster(&self) -> Result<ClusterReply, ClientError> {
        self.get_json("/v1/nagaya/cluster", None).await
    }

    pub async fn get_profile(&self, host: Option<&str>) -> Result<Value, ClientError> {
        let mut pairs = Vec::new();
        if let Some(h) = host {
            pairs.push(("host", h.to_owned()));
        }
        let query = build_query(&pairs);
        self.get_json("/v1/nagaya/profile", query.as_deref()).await
    }

    pub async fn put_profile(
        &self,
        host: Option<&str>,
        version: Option<u64>,
        profile: &Value,
    ) -> Result<Value, ClientError> {
        let mut pairs = Vec::new();
        if let Some(h) = host {
            pairs.push(("host", h.to_owned()));
        }
        if let Some(v) = version {
            pairs.push(("version", v.to_string()));
        }
        let query = build_query(&pairs);
        self.put_json("/v1/nagaya/profile", query.as_deref(), profile, &[200, 202])
            .await
    }

    pub async fn load_engine(
        &self,
        name: &str,
        host: Option<&str>,
        body: Option<&LoadBody>,
    ) -> Result<Value, ClientError> {
        let path = format!("/v1/nagaya/engines/{}/load", encode_segment(name));
        let mut pairs = Vec::new();
        if let Some(h) = host {
            pairs.push(("host", h.to_owned()));
        }
        let query = build_query(&pairs);
        let mut req = match body {
            Some(b) => RawRequest::json(Method::POST, &path, json_body(b)?),
            None => RawRequest::empty(Method::POST, &path),
        };
        req.query = query.as_deref();
        req.expect_status = &[200, 202];
        self.transport().json(req).await
    }

    pub async fn unload_engine(&self, name: &str, host: Option<&str>) -> Result<Value, ClientError> {
        let path = format!("/v1/nagaya/engines/{}/unload", encode_segment(name));
        let mut pairs = Vec::new();
        if let Some(h) = host {
            pairs.push(("host", h.to_owned()));
        }
        let query = build_query(&pairs);
        let mut req = RawRequest::empty(Method::POST, &path);
        req.query = query.as_deref();
        req.expect_status = &[200, 202];
        self.transport().json(req).await
    }

    pub async fn release_device(&self, id: u32) -> Result<Value, ClientError> {
        let path = format!("/v1/nagaya/devices/{id}/release");
        let mut req = RawRequest::empty(Method::POST, &path);
        req.expect_status = &[200, 202];
        self.transport().json(req).await
    }

    pub async fn reclaim_device(&self, id: u32) -> Result<Value, ClientError> {
        let path = format!("/v1/nagaya/devices/{id}/reclaim");
        let mut req = RawRequest::empty(Method::POST, &path);
        req.expect_status = &[200, 202];
        self.transport().json(req).await
    }

    pub async fn device_busy(&self, id: u32) -> Result<DeviceBusy, ClientError> {
        let path = format!("/v1/nagaya/devices/{id}/busy");
        self.get_json(&path, None).await
    }

    // ---- OpenAI `/v1/*` routes

    pub async fn list_models(&self) -> Result<ModelList, ClientError> {
        self.get_json("/v1/models", None).await
    }

    pub async fn get_model(&self, model: &str) -> Result<ModelObject, ClientError> {
        let path = format!("/v1/models/{}", encode_segment(model));
        self.get_json(&path, None).await
    }

    pub async fn chat_completions(&self, req: &ChatCompletionRequest) -> Result<ChatCompletionResponse, ClientError> {
        self.post_json("/v1/chat/completions", req).await
    }

    pub async fn chat_completions_stream(
        &self,
        req: &ChatCompletionRequest,
    ) -> Result<EventStream<ChatCompletionChunk>, ClientError> {
        let mut streaming_req = req.clone();
        streaming_req.stream = Some(true);
        let bytes = json_body(&streaming_req)?;
        let http_req = RawRequest::json(Method::POST, "/v1/chat/completions", bytes);
        let idle = self.sse_idle_timeout.or(self.request_timeout);
        let (req_id, body) = self.transport().sse_open(http_req).await?;
        Ok(sse::decode_sse_stream(body, idle, move |frame| {
            sse::decode_openai_chunk(frame, req_id.as_deref())
        }))
    }

    pub async fn openai_embeddings(
        &self,
        req: &OpenAiEmbeddingsRequest,
    ) -> Result<OpenAiEmbeddingsResponse, ClientError> {
        self.post_json("/v1/embeddings", req).await
    }

    pub async fn images_generations(&self, req: &ImageGenerationRequest) -> Result<ImagesResponse, ClientError> {
        self.post_json("/v1/images/generations", req).await
    }

    pub async fn images_edits(&self, req: &ImageEditRequest) -> Result<ImagesResponse, ClientError> {
        self.post_json("/v1/images/edits", req).await
    }

    pub async fn audio_speech(&self, req: &AudioSpeechRequest) -> Result<AudioSpeechResponse, ClientError> {
        let bytes = json_body(req)?;
        let http_req = RawRequest::json(Method::POST, "/v1/audio/speech", bytes);
        self.transport().audio_speech(http_req).await
    }
}
