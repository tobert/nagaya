//! The routes of a device (spec 3.3b, "The release of a device"): `POST /v1/nagaya/devices/{id}/release` and
//! `POST /v1/nagaya/devices/{id}/reclaim`. `GET /v1/nagaya/devices/{id}/busy` shows the long pass that runs on the
//! device (spec 7.4).
//!
//! A release unloads each loaded engine of the device, and the device takes no load until a reclaim. A reclaim loads
//! the resident engines of the device again. Thus a card test runs on the device while the other devices serve.

use std::sync::Arc;
use std::sync::mpsc;

use axum::Router;
use axum::extract::{Extension, Path, State};
use axum::http::StatusCode;
use axum::response::Response;
use axum::routing::{get, post};
use nagaya_api::error::ErrorType;
use serde::Serialize;

use super::errors::Failure;
use super::routes::json;
use super::{Api, RequestId};
use crate::process::{DeviceReply, LongPass};
use crate::reprofile::ProfileCall;
use crate::service::error::ServiceError;

/// The device routes. The caller adds the fallbacks.
pub(super) fn routes() -> Router<Arc<Api>> {
    Router::new()
        .route("/v1/nagaya/devices/{id}/release", post(release))
        .route("/v1/nagaya/devices/{id}/reclaim", post(reclaim))
        .route("/v1/nagaya/devices/{id}/busy", get(busy))
}

/// The body of a 202 of a release: the engines that unload, in the order of the profile.
#[derive(Serialize)]
struct Releasing {
    device: u32,
    unload: Vec<String>,
}

/// The body of a 202 of a reclaim: the engines that load, in the order of the profile.
#[derive(Serialize)]
struct Reclaiming {
    device: u32,
    load: Vec<String>,
}

/// The body of a 200: the device needs no swap.
#[derive(Serialize)]
struct Already {
    device: u32,
    status: &'static str,
}

async fn release(
    State(api): State<Arc<Api>>,
    Extension(id): Extension<RequestId>,
    Path(device): Path<String>,
) -> Response {
    ask(api, id, device, true).await
}

async fn reclaim(
    State(api): State<Arc<Api>>,
    Extension(id): Extension<RequestId>,
    Path(device): Path<String>,
) -> Response {
    ask(api, id, device, false).await
}

/// A 404 that names `id`.
fn not_found(message: String) -> Failure {
    let mut failure = Failure::new(StatusCode::NOT_FOUND, ErrorType::NotFound, message);
    failure.body.error.param = Some("id".to_owned());
    failure
}

/// Release or reclaim the device of the path, by the active profile.
async fn ask(api: Arc<Api>, id: RequestId, device: String, release: bool) -> Response {
    let Ok(device) = device.parse::<u32>() else {
        return not_found(format!(
            "nothing changed: `{device}` is not a device id; send the number of a device, as the profile names it"
        ))
        .respond(&id);
    };
    let (Some(ports), Some(calls)) = (api.loads(), api.profile_calls()) else {
        return Failure::new(
            StatusCode::NOT_FOUND,
            ErrorType::NotFound,
            "this server has no devices to release; the device routes need a process",
        )
        .respond(&id);
    };
    // The groups answer after the swaps that they run now, so the ask waits on a call thread (spec 3.2).
    let result = api
        .call(move || {
            let (reply, answer) = mpsc::channel();
            calls
                .send(ProfileCall::Get(reply))
                .map_err(|_| ServiceError::Stopping)?;
            let profile = answer.recv().map_err(|_| ServiceError::Stopping)?;
            Ok(if release {
                ports.release_device(device, &profile)
            } else {
                ports.reclaim_device(device, &profile)
            })
        })
        .await;
    match result {
        Err(failure) => failure.respond(&id),
        Ok(Err(error)) => super::loads::refusal(&error).respond(&id),
        Ok(Ok(DeviceReply::Started(names))) if release => {
            json(StatusCode::ACCEPTED, &Releasing { device, unload: names })
        }
        Ok(Ok(DeviceReply::Started(names))) => json(StatusCode::ACCEPTED, &Reclaiming { device, load: names }),
        Ok(Ok(DeviceReply::Already)) => json(
            StatusCode::OK,
            &Already {
                device,
                status: if release { "released" } else { "in use" },
            },
        ),
    }
}

/// The body of a `busy`: the device, and the long pass that runs on it, or `null` (spec 7.4).
#[derive(Serialize)]
struct Busy {
    device: u32,
    long_pass: Option<LongPass>,
}

/// Show the long pass that runs on the device of the path. The route reads only, so it waits for no group.
async fn busy(
    State(api): State<Arc<Api>>,
    Extension(id): Extension<RequestId>,
    Path(device): Path<String>,
) -> Response {
    let Ok(device) = device.parse::<u32>() else {
        return not_found(format!(
            "`{device}` is not a device id; send the number of a device, as the profile names it"
        ))
        .respond(&id);
    };
    let (Some(ports), Some(calls)) = (api.loads(), api.profile_calls()) else {
        return Failure::new(
            StatusCode::NOT_FOUND,
            ErrorType::NotFound,
            "this server has no devices to show; the device routes need a process",
        )
        .respond(&id);
    };
    let named = api
        .call(move || {
            let (reply, answer) = mpsc::channel();
            calls
                .send(ProfileCall::Get(reply))
                .map_err(|_| ServiceError::Stopping)?;
            let profile = answer.recv().map_err(|_| ServiceError::Stopping)?;
            Ok(profile.engines.iter().any(|engine| engine.devices.contains(&device)))
        })
        .await;
    match named {
        Err(failure) => failure.respond(&id),
        Ok(false) => not_found(format!(
            "no engine of the profile names device {device}; the profile names the devices of each engine"
        ))
        .respond(&id),
        Ok(true) => json(
            StatusCode::OK,
            &Busy {
                device,
                long_pass: ports.long_passes().on_device(device),
            },
        ),
    }
}
