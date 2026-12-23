//! `GET /v1/models` and `GET /v1/models/{model}`.

use std::sync::Arc;

use axum::extract::{Extension, Path, State};
use axum::http::StatusCode;
use axum::response::Response;
use nagaya_api::error::ErrorType;
use nagaya_api::openai::{ModelList, ModelObject};

use super::created;
use crate::http::errors::Failure;
use crate::http::routes::json;
use crate::http::{Api, RequestId};

const OWNED_BY: &str = "nagaya";

pub(super) async fn list(State(api): State<Arc<Api>>) -> Response {
    let ts = created();
    let mut data = Vec::new();
    for model in api.identity().models {
        data.push(ModelObject::new(model.model, ts, OWNED_BY));
        for alias in model.aliases {
            data.push(ModelObject::new(alias, ts, OWNED_BY));
        }
    }
    json(StatusCode::OK, &ModelList::new(data))
}

pub(super) async fn get(
    State(api): State<Arc<Api>>,
    Extension(id): Extension<RequestId>,
    Path(name): Path<String>,
) -> Response {
    let ts = created();
    match api.identity().models.into_iter().find(|m| m.is_named(&name)) {
        Some(model) => json(StatusCode::OK, &ModelObject::new(model.model, ts, OWNED_BY)),
        None => Failure::new(
            StatusCode::NOT_FOUND,
            ErrorType::NotFound,
            format!("model `{name}` is not served here; GET /v1/models lists available models"),
        )
        .respond(&id),
    }
}
