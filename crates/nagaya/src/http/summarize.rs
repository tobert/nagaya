//! `POST /v1/nagaya/analysis/summarize` (spec 11.20).
//!
//! Validates the request against the served model, runs windowing and generation or `describe` extraction on a call
//! thread, and leaves peer + object forwarding to the `forward` middleware layer (spec 11.1a).

use std::sync::Arc;

use axum::Router;
use axum::body::Body;
use axum::extract::{Extension, State};
use axum::response::Response;
use axum::routing::post;
use nagaya_api::Invalid;
use nagaya_api::identity::ModelStatus;
use nagaya_model::summarize::{SummarizeRequest, validate_request};

use super::errors::{Failure, parse};
use super::routes::{answer, bytes};
use super::{Api, RequestId};
use crate::service::error::ServiceError;

type Shared = State<Arc<Api>>;
type Id = Extension<RequestId>;

/// Register `POST /v1/nagaya/analysis/summarize`.
pub fn routes() -> Router<Arc<Api>> {
    Router::new().route("/v1/nagaya/analysis/summarize", post(summarize))
}

async fn summarize(State(api): Shared, Extension(id): Id, body: Body) -> Response {
    let result = async {
        let request: SummarizeRequest = parse(&bytes(body).await?, "summarize")?;
        let served = match api.route(&request.model) {
            Ok(served) => served,
            Err(failure) => {
                // Non-text models (embedding, image, speech-only) get a 400 naming `model` when ready.
                let identity = api.identity();
                if let Ok(model) = identity.route(&request.model) {
                    if model.status != ModelStatus::Ready {
                        return Err(Failure::unavailable(model));
                    }
                    return Err(Failure::from(ServiceError::Invalid(Invalid::param(
                        "model",
                        format!(
                            "nothing ran: model {} does not generate text summaries; choose a text or multimodal model",
                            model.model
                        ),
                    ))));
                }
                return Err(failure);
            }
        };
        let served_model = api.served_model(&served);
        let validated = validate_request(&request, &served_model).map_err(ServiceError::Invalid)?;
        let inner = Arc::clone(&api);
        api.call(move || crate::summarize::run(&inner, &served, &served_model, request, validated))
            .await
    }
    .await;
    answer(&id, result)
}
