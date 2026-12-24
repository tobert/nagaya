//! The `/v1/nagaya` routes (spec 11, `nagaya-api`).

use std::sync::Arc;

use axum::Router;
use axum::body::{Body, Bytes};
use axum::extract::{Extension, Path, State};
use axum::http::header::CONTENT_TYPE;
use axum::http::{HeaderMap, Method, StatusCode, Uri};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use nagaya_api::SnapshotId;
use nagaya_api::context::{ContextBuild, ContextBuilt};
use nagaya_api::decision::{DecisionRequest, Signals};
use nagaya_api::embeddings::EmbeddingsRequest;
use nagaya_api::error::ErrorType;
use nagaya_api::generation::GenerationRequest;
use nagaya_api::identity::{Capability, ServedModel};
use nagaya_api::pins::PinsPut;
use nagaya_api::reads::ReadsRequest;
use serde::Serialize;
use serde_json::json;

use super::errors::{Failure, parse};
use super::peers;
use super::{Api, MAX_BODY_BYTES, RequestId};
use crate::service::Schedule;
use crate::service::error::ServiceError;

type Shared = State<Arc<Api>>;
type Id = Extension<RequestId>;

/// The routes of the `/v1/nagaya` endpoint table. A route that does not exist is a 404 `not_found`, also for a known path with
/// another method.
pub fn routes() -> Router<Arc<Api>> {
    Router::new()
        .route("/v1/nagaya/identity", get(identity))
        .route("/v1/nagaya/contexts", post(contexts))
        .route("/v1/nagaya/contexts/{id}", get(context_get))
        .route("/v1/nagaya/snapshots/{id}", get(snapshot))
        .route(
            "/v1/nagaya/pins/{owner}",
            get(pins_get).put(pins_put).delete(pins_delete),
        )
        .route("/v1/nagaya/specs", get(specs_list).post(specs_post))
        .route("/v1/nagaya/specs/{spec_id}", get(spec_get).delete(spec_delete))
        .route("/v1/nagaya/decisions", post(decisions))
        .route("/v1/nagaya/reads", post(reads))
        .route("/v1/nagaya/generations", post(generations))
        .route("/v1/nagaya/embeddings", post(embeddings))
        .route("/v1/nagaya/control-vectors", post(control_vectors))
        .merge(super::extensions::routes())
        .merge(super::openai::routes())
        .merge(super::beats::routes())
        .merge(super::summarize::routes())
        .merge(super::objects::routes())
        .merge(super::loads::routes())
        .merge(super::devices::routes())
        .merge(super::profile::routes())
        .merge(super::cluster::routes())
        .merge(super::lab::routes())
        .fallback(unknown)
        .method_not_allowed_fallback(unknown)
}

/// A JSON response.
pub(super) fn json<T: Serialize>(status: StatusCode, value: &T) -> Response {
    (status, axum::Json(value)).into_response()
}

pub(super) fn answer<T: Serialize>(id: &RequestId, result: Result<T, Failure>) -> Response {
    match result {
        Ok(value) => json(StatusCode::OK, &value),
        Err(failure) => failure.respond(id),
    }
}

fn empty(id: &RequestId, result: Result<(), Failure>) -> Response {
    match result {
        Ok(()) => StatusCode::NO_CONTENT.into_response(),
        Err(failure) => failure.respond(id),
    }
}

/// The bytes of a request body. A body past [`MAX_BODY_BYTES`] is a 413 `too_large`. A body that does not arrive whole
/// is a 400 `invalid_request`, because the body is outside the schema (nagaya-api "Errors").
pub(super) async fn bytes(body: Body) -> Result<Bytes, Failure> {
    axum::body::to_bytes(body, MAX_BODY_BYTES).await.map_err(|error| {
        let limit =
            std::error::Error::source(&error).is_some_and(|source| source.is::<http_body_util::LengthLimitError>());
        if limit {
            let mut failure = Failure::new(
                StatusCode::PAYLOAD_TOO_LARGE,
                ErrorType::TooLarge,
                format!("nothing ran: the body is past {MAX_BODY_BYTES} bytes; send less"),
            );
            failure.body.error.param = Some("body".to_owned());
            failure
        } else {
            Failure::from(ServiceError::Invalid(nagaya_api::Invalid::param(
                "body",
                format!("nothing ran: the body did not arrive whole ({error}); send the request again"),
            )))
        }
    })
}

async fn unknown(Extension(id): Id) -> Response {
    Failure::new(
        StatusCode::NOT_FOUND,
        ErrorType::NotFound,
        "no route has this method and path; docs/spec.md lists the routes",
    )
    .respond(&id)
}

async fn identity(State(api): Shared) -> Response {
    json(StatusCode::OK, &api.identity())
}

/// The body of a request with each context that names a `parent` made whole (nagaya-api "Context records", spec 11.13).
/// `close` is false only for a generation. A body with no `parent` goes on as its bytes came, and so does a body that
/// is not JSON: its route gives the 400. The read of a parent runs on a call thread.
pub(super) async fn whole(api: &Api, body: Bytes, close: bool) -> Result<Bytes, Failure> {
    let Ok(mut value) = serde_json::from_slice::<serde_json::Value>(&body) else {
        return Ok(body);
    };
    if !crate::service::records::names_parent(&value) {
        return Ok(body);
    }
    let value = match api.home() {
        Ok(home) => {
            api.call(move || {
                home.service.resolve(&mut value, close)?;
                Ok(value)
            })
            .await?
        }
        // A node with no home holds no record, so each parent is a miss (spec 6.17).
        Err(_) => {
            crate::service::resolve_with(&mut value, close, &mut |_| Ok(None)).map_err(Failure::from)?;
            value
        }
    };
    Ok(Bytes::from(serde_json::to_vec(&value).expect("a JSON value is JSON")))
}

/// A context record by its id (nagaya-api "Context records"): `{id, context}`, with the context whole. On a miss, the
/// first peer that holds the record answers (spec 11.1a, "Context records in the cluster").
async fn context_get(
    State(api): Shared,
    Extension(id): Id,
    Path(record): Path<String>,
    uri: Uri,
    headers: HeaderMap,
) -> Response {
    if let Err(failure) = path_id(&record) {
        return failure.respond(&id);
    }
    let result = async {
        let home = api.home()?;
        let record = nagaya_api::ContextId::parse(record).map_err(|e| Failure::from(ServiceError::internal(e)))?;
        let context = {
            let record = record.clone();
            api.call(move || home.service.record(&record)).await?
        };
        Ok(json!({"id": record, "context": context}))
    }
    .await;
    read_by_id(&api, answer(&id, result), &uri, &headers, &id).await
}

async fn contexts(State(api): Shared, Extension(id): Id, body: Body) -> Response {
    let result = async {
        let request: ContextBuild = parse(&whole(&api, bytes(body).await?, true).await?, "context")?;
        let served = api.route_contexts(&request.model, &[&request.context], false)?;
        let dry_run = request.dry_run.unwrap_or(false);
        let schedule = Schedule::of(request.class, request.priority);
        let model = served.service.model().to_owned();
        let built = api
            .call(move || served.service.build(&request.context, dry_run, schedule))
            .await?;
        Ok(ContextBuilt {
            model,
            head: built.head.unwrap_or_else(|| recipe_head(&built.head_recipe)),
            usage: built.usage,
            from: built.from,
            dry_run,
            context: built.context,
            snapshots: built.snapshots,
            cartridge: built.cartridge,
        })
    }
    .await;
    answer(&id, result)
}

/// The head of a build that names no held head, such as a dry run: `blake3:` and the hex of the head's recipe (spec
/// 11.3c). No store entry has this id, so a snapshot read or a pin of it finds nothing.
fn recipe_head(recipe: &nagaya_store::RecipeId) -> SnapshotId {
    SnapshotId::parse(format!("blake3:{}", recipe.hex())).expect("a recipe id is a whole BLAKE3 hash")
}

/// A read by id: from this node, or on a miss from the first peer that holds the thing (spec 11.1a, "The routes with
/// no model"). A node that serves no text model holds no snapshot or spec, so it asks the peers too. Only the peers
/// that declare `pins` serve a text model, so only they get the call.
async fn read_by_id(api: &Api, local: Response, uri: &Uri, headers: &HeaderMap, id: &RequestId) -> Response {
    let missed = peers::is_miss(local.status()) || api.home().is_err();
    let call = peers::call(Method::GET, &peers::raw_path(uri), headers, &[], Bytes::new(), id);
    peers::read_on_miss(api, local, missed, false, Some(Capability::Pins), call, headers).await
}

/// The answer of this node to a write of pins or specs, when it serves a text model and so takes part.
fn home_answer(api: &Api) -> Option<Arc<super::Served>> {
    api.home().ok()
}

/// The response of a write that no node took: the failure of a node that serves no text model.
fn no_home(api: &Api, id: &RequestId) -> Response {
    match api.home() {
        Ok(_) => unreachable!("a node with a home answers a write itself"),
        Err(failure) => failure.respond(id),
    }
}

async fn snapshot(
    State(api): Shared,
    Extension(id): Id,
    Path(snapshot): Path<String>,
    uri: Uri,
    headers: HeaderMap,
) -> Response {
    let local = snapshot_here(&api, snapshot, &id).await;
    read_by_id(&api, local, &uri, &headers, &id).await
}

async fn snapshot_here(api: &Api, snapshot: String, id: &RequestId) -> Response {
    let result = async {
        let home = api.home()?;
        let snapshot = path_id(&snapshot)
            .and_then(|_| SnapshotId::parse(snapshot.clone()).map_err(|e| Failure::from(ServiceError::internal(e))))?;
        api.call(move || home.service.snapshot(&snapshot)).await
    }
    .await;
    answer(id, result)
}

/// A `PUT` of pins goes to each live node that declares `pins`, and each node pins the snapshots that it holds (spec
/// 11.1a, "The routes with no model").
async fn pins_put(
    State(api): Shared,
    Extension(id): Id,
    Path(owner): Path<String>,
    uri: Uri,
    headers: HeaderMap,
    body: Body,
) -> Response {
    let body = match bytes(body).await {
        Ok(body) => body,
        Err(failure) => return failure.respond(&id),
    };
    let local = match home_answer(&api) {
        Some(home) => {
            let result = async {
                let put: PinsPut = parse(&body, "pins")?;
                api.call(move || home.service.put_pins(&owner, &put)).await
            }
            .await;
            Some(answer(&id, result))
        }
        None => None,
    };
    let call = peers::call(
        Method::PUT,
        &peers::raw_path(&uri),
        &headers,
        &[CONTENT_TYPE],
        body,
        &id,
    );
    let answers = peers::write_all(&api, local, call, Capability::Pins, &headers).await;
    peers::join_sets(answers, &["snapshots", "contexts"], true, || no_home(&api, &id))
}

async fn pins_get(
    State(api): Shared,
    Extension(id): Id,
    Path(owner): Path<String>,
    uri: Uri,
    headers: HeaderMap,
) -> Response {
    let local = match home_answer(&api) {
        Some(home) => Some(answer(&id, api.call(move || home.service.get_pins(&owner)).await)),
        None => None,
    };
    let call = peers::call(Method::GET, &peers::raw_path(&uri), &headers, &[], Bytes::new(), &id);
    let answers = peers::write_all(&api, local, call, Capability::Pins, &headers).await;
    peers::join_sets(answers, &["snapshots", "contexts"], false, || no_home(&api, &id))
}

async fn pins_delete(
    State(api): Shared,
    Extension(id): Id,
    Path(owner): Path<String>,
    uri: Uri,
    headers: HeaderMap,
) -> Response {
    let local = match home_answer(&api) {
        Some(home) => Some(empty(&id, api.call(move || home.service.delete_pins(&owner)).await)),
        None => None,
    };
    let call = peers::call(Method::DELETE, &peers::raw_path(&uri), &headers, &[], Bytes::new(), &id);
    let answers = peers::write_all(&api, local, call, Capability::Pins, &headers).await;
    peers::join_delete(answers, || no_home(&api, &id))
}

async fn specs_post(State(api): Shared, Extension(id): Id, body: Body) -> Response {
    let result = async {
        let home = api.home()?;
        let spec: serde_json::Value = parse(&bytes(body).await?, "spec")?;
        api.call(move || home.service.hold_spec(spec)).await
    }
    .await;
    answer(&id, result)
}

async fn specs_list(State(api): Shared, Extension(id): Id) -> Response {
    let result = async {
        let home = api.home()?;
        let specs = api.call(move || Ok(home.service.specs())).await?;
        Ok(json!({"specs": specs}))
    }
    .await;
    answer(&id, result)
}

/// Checks a content id in a path: an id that is not whole is a `400` naming `id`, and the server never looks up a
/// prefix (nagaya-api "Content ids").
pub(super) fn path_id(id: &str) -> Result<(), Failure> {
    match nagaya_api::content_id_problem(id) {
        None => Ok(()),
        Some(problem) => Err(Failure::from(ServiceError::Invalid(nagaya_api::Invalid::param(
            "id",
            format!("nothing was looked up: {problem}"),
        )))),
    }
}

async fn spec_get(
    State(api): Shared,
    Extension(id): Id,
    Path(spec_id): Path<String>,
    uri: Uri,
    headers: HeaderMap,
) -> Response {
    if let Err(failure) = path_id(&spec_id) {
        return failure.respond(&id);
    }
    let result = async {
        let home = api.home()?;
        api.call(move || home.service.spec(&spec_id)).await
    }
    .await;
    read_by_id(&api, answer(&id, result), &uri, &headers, &id).await
}

/// A `DELETE` of a spec goes to each live node that declares `pins`: a 204 when any node held the spec (spec 11.1a).
async fn spec_delete(
    State(api): Shared,
    Extension(id): Id,
    Path(spec_id): Path<String>,
    uri: Uri,
    headers: HeaderMap,
) -> Response {
    if let Err(failure) = path_id(&spec_id) {
        return failure.respond(&id);
    }
    let local = match home_answer(&api) {
        Some(home) => Some(empty(&id, api.call(move || home.service.drop_spec(&spec_id)).await)),
        None => None,
    };
    let call = peers::call(Method::DELETE, &peers::raw_path(&uri), &headers, &[], Bytes::new(), &id);
    let answers = peers::write_all(&api, local, call, Capability::Pins, &headers).await;
    peers::join_delete(answers, || no_home(&api, &id))
}

async fn decisions(State(api): Shared, Extension(id): Id, body: Body) -> Response {
    let result = async {
        let request: DecisionRequest = parse(&whole(&api, bytes(body).await?, true).await?, "decision")?;
        let contexts: Vec<_> = request.contexts.iter().collect();
        let served = api.route_contexts(&request.model, &contexts, true)?;
        let mut response = api.call(move || served.service.decide(&request)).await?;
        if let Some(signals) = response.signals.as_mut() {
            keep_read_places(signals);
        }
        Ok(response)
    }
    .await;
    answer(&id, result)
}

async fn reads(State(api): Shared, Extension(id): Id, body: Body) -> Response {
    let result = async {
        let request: ReadsRequest = parse(&whole(&api, bytes(body).await?, true).await?, "reads")?;
        let contexts: Vec<_> = request.contexts.iter().collect();
        let served = api.route_contexts(&request.model, &contexts, true)?;
        let mut response = api.call(move || served.service.read(&request)).await?;
        if let Some(signals) = response.signals.as_mut() {
            keep_read_places(signals);
        }
        Ok(response)
    }
    .await;
    answer(&id, result)
}

/// Embeddings (nagaya-api "Embeddings"). A served embedding model gets its job (spec 11.10). Each other served model is a
/// 400 that names `model`, as nagaya-api's contract asks. nagaya-api's checks run before the 503 of a model that is not ready.
async fn embeddings(State(api): Shared, Extension(id): Id, body: Body) -> Response {
    let request = async {
        let request: EmbeddingsRequest = parse(&bytes(body).await?, "embeddings")?;
        if let Some((service, model)) = super::embeddings::route(&api, &request.model) {
            request.check(&model).map_err(ServiceError::Invalid)?;
            if model.status != nagaya_api::identity::ModelStatus::Ready {
                return Err(Failure::unavailable(&model));
            }
            return Ok((service, model, request));
        }
        // Any other served model has no embedding service, so nagaya-api's check refuses it with a 400 that names `model`.
        let identity = api.identity();
        let served = identity.route(&request.model).map_err(ServiceError::Invalid)?;
        request.check(served).map_err(ServiceError::Invalid)?;
        if served.status != nagaya_api::identity::ModelStatus::Ready {
            return Err(Failure::unavailable(served));
        }
        Err(Failure::from(ServiceError::Invalid(nagaya_api::Invalid::param(
            "model",
            format!(
                "nothing ran: model {} declares embed, but it has no embedding service here",
                served.model
            ),
        ))))
    }
    .await;
    match request {
        Ok((service, model, request)) => super::embeddings::serve(api, service, model, request, id).await,
        Err(failure) => failure.respond(&id),
    }
}

/// A control vector (nagaya-api "Control vectors", spec 11.12). nagaya-api's `validate` and `check` run first, then the 503 of a
/// model that is not ready. The job of the text service makes the vector, and the object store holds its bytes.
async fn control_vectors(State(api): Shared, Extension(id): Id, body: Body) -> Response {
    let result = async {
        let body = whole(&api, bytes(body).await?, true).await?;
        let request: nagaya_api::control::ControlVectorRequest = parse(&body, "control-vectors")?;
        request.validate().map_err(ServiceError::Invalid)?;
        let identity = api.identity();
        let model = identity.route(&request.model).map_err(ServiceError::Invalid)?;
        request.check(model).map_err(ServiceError::Invalid)?;
        if model.status != nagaya_api::identity::ModelStatus::Ready {
            return Err(Failure::unavailable(model));
        }
        let served = api.route(&request.model)?;
        let inner = Arc::clone(&api);
        api.call(move || {
            let put = |bytes: &[u8]| {
                let id = super::voice::seal(&inner, bytes, nagaya_api::control::MEDIA_TYPE)?;
                Ok(nagaya_api::ids::ContentId::parse(format!("blake3:{}", id.hex()))
                    .expect("a content id makes a valid API id"))
            };
            served.service.control_vector(&request, &put)
        })
        .await
    }
    .await;
    answer(&id, result)
}

/// A generation of a served model with no text replies.
enum Media {
    Speech(Arc<crate::speech::SpeechService>, ServedModel, GenerationRequest),
    Image(Arc<crate::image::ImageService>, ServedModel, GenerationRequest),
}

async fn generations(State(api): Shared, Extension(id): Id, body: Body) -> Response {
    let body = async { whole(&api, bytes(body).await?, false).await }.await;
    let body = match body {
        Ok(body) => body,
        Err(failure) => return failure.respond(&id),
    };
    // A request with `forks` or `contexts` writes several replies (nagaya-api "Several replies", spec 11.15).
    match super::replies::several(&api, &body) {
        Ok(Some(split)) => return super::replies::generation(api, split, id).await,
        Ok(None) => {}
        Err(failure) => return failure.respond(&id),
    }
    let request = async {
        let request: GenerationRequest = parse(&body, "generation")?;
        if let Some((service, model)) = super::voice::route(&api, &request.model) {
            if model.status != nagaya_api::identity::ModelStatus::Ready {
                return Err(Failure::unavailable(&model));
            }
            Api::check_thinking(&model, &[&request.context], false)?;
            return Ok(Err(Media::Speech(service, model, request)));
        }
        if let Some((service, model)) = super::image::route(&api, &request.model) {
            if model.status != nagaya_api::identity::ModelStatus::Ready {
                return Err(Failure::unavailable(&model));
            }
            Api::check_thinking(&model, &[&request.context], false)?;
            return Ok(Err(Media::Image(service, model, request)));
        }
        let served = api.route_contexts(&request.model, &[&request.context], false)?;
        Ok::<_, Failure>(Ok((request, served)))
    }
    .await;
    let (request, served) = match request {
        Ok(Ok(found)) => found,
        Ok(Err(Media::Speech(service, model, request))) => {
            return super::voice::generation(api, service, model, request, id).await;
        }
        Ok(Err(Media::Image(service, model, request))) => {
            return super::image::generation(api, service, model, request, id).await;
        }
        Err(failure) => return failure.respond(&id),
    };
    if super::speech_out::wants_audio(&served, &request) {
        return super::speech_out::generation(api, served, request, id).await;
    }
    if request.stream.unwrap_or(false) {
        return super::stream::generation(api, served, request, id).await;
    }
    let result = api.call(move || served.service.generate(&request, None)).await;
    answer(&id, result)
}

/// Keep the control text hits whose place the API names: `case`, `spec` and `suffix:<i>` (`nagaya-api` rules, rule 2).
/// A family also finds hits in the messages of a context, as `message:<i>`. The API names no place for
/// those, so a response does not report them.
pub fn keep_read_places(signals: &mut Signals) {
    signals.control_text.retain(|hit| {
        hit.r#where == "case"
            || hit.r#where == "spec"
            || hit
                .r#where
                .strip_prefix("suffix:")
                .is_some_and(|index| !index.is_empty() && index.bytes().all(|byte| byte.is_ascii_digit()))
    });
}
