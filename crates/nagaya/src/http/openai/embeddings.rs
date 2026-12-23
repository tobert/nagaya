//! `POST /v1/embeddings` backed by `http::embeddings::serve`.

use std::sync::Arc;

use axum::body::Body;
use axum::extract::{Extension, State};
use axum::http::StatusCode;
use axum::response::Response;
use http_body_util::BodyExt;
use nagaya_api::embeddings::{EmbeddingsRequest, EmbeddingsResponse};
use nagaya_api::identity::ModelStatus;
use nagaya_api::message::Content;
use nagaya_api::openai::{
    OpenAiEmbeddingData, OpenAiEmbeddingInput, OpenAiEmbeddingUsage, OpenAiEmbeddingVector, OpenAiEmbeddingsRequest,
    OpenAiEmbeddingsResponse,
};

use super::{encode_base64, invalid};
use crate::http::errors::{Failure, parse};
use crate::http::routes::{bytes, json};
use crate::http::{Api, RequestId};
use crate::service::error::ServiceError;

#[derive(Clone, Copy)]
enum EncodingFormat {
    Float,
    Base64,
}

pub(super) async fn embeddings(
    State(api): State<Arc<Api>>,
    Extension(id): Extension<RequestId>,
    body: Body,
) -> Response {
    let setup = async {
        let raw = bytes(body).await?;
        let req: OpenAiEmbeddingsRequest = parse(&raw, "embeddings")?;
        let encoding = match req.encoding_format.as_deref() {
            None | Some("float") => EncodingFormat::Float,
            Some("base64") => EncodingFormat::Base64,
            Some(other) => {
                return Err(invalid(
                    "encoding_format",
                    format!("nothing ran: encoding_format is {other:?}; give \"float\" or \"base64\""),
                ));
            }
        };
        let inputs: Vec<String> = match req.input {
            OpenAiEmbeddingInput::Single(text) => {
                if text.is_empty() {
                    return Err(invalid(
                        "input",
                        "nothing ran: input is empty; send a non-empty string or array of strings",
                    ));
                }
                vec![text]
            }
            OpenAiEmbeddingInput::Many(list) => {
                if list.is_empty() {
                    return Err(invalid(
                        "input",
                        "nothing ran: input is an empty array; send at least one non-empty string",
                    ));
                }
                if list.iter().any(String::is_empty) {
                    return Err(invalid(
                        "input",
                        "nothing ran: input contains an empty string; send non-empty strings only",
                    ));
                }
                list
            }
        };

        if let Some((service, model)) = crate::http::embeddings::route(&api, &req.model) {
            let offered = model.embeddings.as_ref().map(|e| e.tasks.as_slice()).unwrap_or(&[]);
            let task = match req.task {
                Some(task) => task,
                None if offered.iter().any(|t| t == "document") => "document".to_owned(),
                None => offered.first().cloned().ok_or_else(|| {
                    invalid(
                        "model",
                        format!("nothing ran: model {} offers no embedding tasks", model.model),
                    )
                })?,
            };
            let native = EmbeddingsRequest {
                model: req.model,
                task,
                inputs: inputs.into_iter().map(Content::Text).collect(),
                dimensions: req.dimensions,
                dry_run: false,
                class: None,
                priority: None,
            };
            native.check(&model).map_err(ServiceError::Invalid)?;
            if model.status != ModelStatus::Ready {
                return Err(Failure::unavailable(&model));
            }
            return Ok((service, model, native, encoding));
        }

        // Non-embedding or unknown model: match native route's 400/503 semantics.
        let identity = api.identity();
        let served = identity.route(&req.model).map_err(ServiceError::Invalid)?;
        if served.status != ModelStatus::Ready {
            return Err(Failure::unavailable(served));
        }
        Err(invalid(
            "model",
            format!(
                "nothing ran: model {} does not declare embed; send embeddings to an embedding model",
                served.model
            ),
        ))
    }
    .await;

    let (service, model, native, encoding) = match setup {
        Ok(ok) => ok,
        Err(failure) => return failure.respond(&id),
    };

    let response = crate::http::embeddings::serve(api.clone(), service, model, native, id.clone()).await;
    if response.status() != StatusCode::OK {
        return response;
    }
    let body_bytes = match response.into_body().collect().await {
        Ok(collected) => collected.to_bytes(),
        Err(error) => {
            return api
                .failed(ServiceError::internal(format!(
                    "cannot read embedding response: {error}"
                )))
                .respond(&id);
        }
    };
    let native_resp: EmbeddingsResponse = match serde_json::from_slice(&body_bytes) {
        Ok(resp) => resp,
        Err(error) => {
            return api
                .failed(ServiceError::internal(format!(
                    "cannot decode embedding response: {error}"
                )))
                .respond(&id);
        }
    };
    let data = native_resp
        .embeddings
        .into_iter()
        .map(|entry| {
            let floats = entry.vector.unwrap_or_default();
            let embedding = match encoding {
                EncodingFormat::Float => OpenAiEmbeddingVector::Float(floats),
                EncodingFormat::Base64 => {
                    let mut raw = Vec::with_capacity(floats.len() * 4);
                    for value in floats {
                        raw.extend_from_slice(&value.to_le_bytes());
                    }
                    OpenAiEmbeddingVector::Base64(encode_base64(&raw))
                }
            };
            OpenAiEmbeddingData {
                object: "embedding".to_owned(),
                embedding,
                index: entry.index as usize,
            }
        })
        .collect();
    let out = OpenAiEmbeddingsResponse {
        object: "list".to_owned(),
        data,
        model: native_resp.model,
        usage: OpenAiEmbeddingUsage {
            prompt_tokens: native_resp.usage.prompt,
            total_tokens: native_resp.usage.prompt,
        },
    };
    json(StatusCode::OK, &out)
}
