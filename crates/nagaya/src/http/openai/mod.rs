//! OpenAI-compatible `/v1/*` HTTP endpoints layered over nagaya's services.
//!
//! Each route validates OpenAI parameters fail-fast, translates into the corresponding native
//! service call without duplicating engine logic, and maps responses back to `nagaya_api::openai`.

mod audio;
mod chat;
mod embeddings;
mod images;
mod models;
pub(super) mod multipart;

use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use axum::Router;
use axum::routing::{get, post};
use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64;
use nagaya_api::objects::mime_problem;
use nagaya_store::ContentId;

use super::Api;
use super::errors::Failure;
use crate::service::error::ServiceError;

pub(super) fn routes() -> Router<Arc<Api>> {
    Router::new()
        .route("/v1/models", get(models::list))
        .route("/v1/models/{model}", get(models::get))
        .route("/v1/chat/completions", post(chat::completions))
        .route("/v1/embeddings", post(embeddings::embeddings))
        .route("/v1/images/generations", post(images::generations))
        .route("/v1/images/edits", post(images::edits))
        .route("/v1/audio/speech", post(audio::speech))
}

/// Current Unix timestamp in seconds.
pub(super) fn created() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |since| since.as_secs())
}

/// A 400 `invalid_request` naming `param`.
pub(super) fn invalid(param: impl Into<String>, message: impl Into<String>) -> Failure {
    Failure::from(ServiceError::Invalid(nagaya_api::Invalid::param(param, message)))
}

/// Encode bytes with standard base64.
pub(super) fn encode_base64(bytes: &[u8]) -> String {
    BASE64.encode(bytes)
}

/// Decode standard base64 bytes, failing with a 400 naming `param`.
pub(super) fn decode_base64(input: &str, param: &str) -> Result<Vec<u8>, Failure> {
    if input.is_empty() {
        return Err(invalid(
            param,
            format!("nothing ran: {param} is empty; send base64-encoded bytes"),
        ));
    }
    BASE64.decode(input).map_err(|error| {
        invalid(
            param,
            format!("nothing ran: {param} is not valid base64 ({error}); send standard base64"),
        )
    })
}

/// Parse a `data:<mime>;base64,<payload>` URI into `(mime, decoded_bytes)`.
pub(super) fn parse_data_uri(uri: &str, param: &str) -> Result<(String, Vec<u8>), Failure> {
    let rest = uri.strip_prefix("data:").ok_or_else(|| {
        invalid(
            param,
            format!("nothing ran: {param} must be a data:<mime>;base64,<data> URI"),
        )
    })?;
    let (meta, payload) = rest.split_once(',').ok_or_else(|| {
        invalid(
            param,
            format!("nothing ran: {param} data URI is missing the ',' separator"),
        )
    })?;
    let mut parts = meta.split(';');
    let mime = parts.next().unwrap_or("").trim();
    if mime.is_empty() {
        return Err(invalid(
            param,
            format!("nothing ran: {param} data URI has no media type; send data:<mime>;base64,<data>"),
        ));
    }
    if let Some(problem) = mime_problem(mime) {
        return Err(invalid(param, format!("nothing ran: {param} media type {problem}")));
    }
    if !parts.any(|p| p.trim().eq_ignore_ascii_case("base64")) {
        return Err(invalid(
            param,
            format!("nothing ran: {param} data URI must use ;base64 encoding"),
        ));
    }
    let bytes = decode_base64(payload, param)?;
    Ok((mime.to_owned(), bytes))
}

/// True for external HTTP(S) URLs, which are rejected rather than fetched.
pub(super) fn is_external_url(url: &str) -> bool {
    url.starts_with("http://") || url.starts_with("https://")
}

/// Intern raw bytes into the process `ObjectStore` via `voice::seal`.
/// Call from a blocking call thread so control runtime threads never do disk I/O.
pub(super) fn intern_blocking(api: &Api, bytes: &[u8], mime: &str) -> Result<ContentId, ServiceError> {
    super::voice::seal(api, bytes, mime)
}

/// Look up the media type of a held `blake3:<64-hex>` object on a blocking call thread.
pub(super) fn lookup_mime_blocking(api: &Api, id_text: &str, param: &str) -> Result<String, ServiceError> {
    if let Some(problem) = nagaya_api::content_id_problem(id_text) {
        return Err(ServiceError::Invalid(nagaya_api::Invalid::param(
            param,
            format!("nothing ran: {param} {problem}"),
        )));
    }
    let id = ContentId::from_hex(id_text.trim_start_matches("blake3:")).map_err(|_| {
        ServiceError::Invalid(nagaya_api::Invalid::param(
            param,
            format!("nothing ran: {param} is not a content id"),
        ))
    })?;
    let store = api.objects().ok_or_else(|| ServiceError::NotHeld {
        param: param.to_owned(),
        message: format!("nothing ran: {param} references {id_text}, but this server has no object store"),
    })?;
    let mime = store
        .lock()
        .expect("the object store lock is poisoned")
        .mime_of(&id)
        .map(str::to_owned);
    mime.ok_or_else(|| ServiceError::NotHeld {
        param: param.to_owned(),
        message: format!("nothing ran: {param} references {id_text}, which the server does not hold; PUT it first"),
    })
}

/// Read the raw bytes of a held `blake3:<64-hex>` object on a blocking call thread.
pub(super) fn read_object_blocking(api: &Api, id_text: &str) -> Result<Vec<u8>, ServiceError> {
    let id = ContentId::from_hex(id_text.trim_start_matches("blake3:"))
        .map_err(|_| ServiceError::internal(format!("sealed output id `{id_text}` is not a valid content id")))?;
    let store = api
        .objects()
        .ok_or_else(|| ServiceError::internal("a model with outputs is served with no object store"))?;
    let found = store
        .lock()
        .expect("the object store lock is poisoned")
        .get(&id, super::objects::now_ms())
        .map_err(|e| ServiceError::internal(e.to_string()))?
        .ok_or_else(|| ServiceError::internal(format!("sealed output {id_text} disappeared from object store")))?;
    std::fs::read(&found.path)
        .map_err(|e| ServiceError::internal(format!("cannot read `{}`: {e}", found.path.display())))
}
