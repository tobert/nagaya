//! The lab route `cartridges` (`docs/lab.md`, "Cartridges of a span") with the fake engine and the toy family. The toy
//! reads no cartridges, so each request is refused before it reads the store, and each refusal names its member. The
//! export itself is gated on a B70 (`nagaya-mk-inkling2-bmg` tests `xe_span`, and the demos of `tools/demos`).

mod council_support;

use std::collections::BTreeMap;
use std::sync::Arc;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use council_support::{ENGINE, Fixture, TermFactory};
use nagaya::council::{Service, ServiceConfig};
use nagaya::http::{Council, Served, router};
use nagaya_family_toy::ToyFamily;
use nagaya_store::objects::ObjectStore;
use serde_json::{Value, json};
use tower::ServiceExt;

const PATH: &str = "/nagaya/v1/lab/cartridges";

fn send(council: &Arc<Council>, body: &Value) -> (StatusCode, Value) {
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap()
        .block_on(async {
            let request = Request::builder()
                .method("POST")
                .uri(PATH)
                .header("content-type", "application/json")
                .body(Body::from(body.to_string()))
                .unwrap();
            let response = router(Arc::clone(council)).oneshot(request).await.unwrap();
            let status = response.status();
            let bytes = axum::body::to_bytes(response.into_body(), 1 << 20).await.unwrap();
            (status, serde_json::from_slice(&bytes).unwrap_or(Value::Null))
        })
}

#[test]
fn an_export_names_the_member_that_refuses_it() {
    let fixture = Fixture::with_factory(TermFactory::toy(), 1 << 20, None, ServiceConfig::new("toy", ENGINE));
    let service = Service::attach_with_clock(
        fixture.process.ports(),
        Arc::new(ToyFamily::new()),
        fixture.directory.path(),
        ServiceConfig::new("toy", ENGINE),
        fixture.reader(),
    )
    .unwrap();
    let served = Served {
        service,
        aliases: Vec::new(),
        device: Some("fake-0".to_owned()),
    };
    let store = ObjectStore::open(&fixture.directory.path().join("objects"), 1 << 24).unwrap();
    let council = Arc::new(
        Council::new(vec![served], None)
            .unwrap()
            .with_objects(store)
            .with_lab(BTreeMap::new()),
    );
    let id = format!("blake3:{}", "ab".repeat(32));
    let param = |body: &Value| body["error"]["param"].as_str().unwrap_or_default().to_owned();

    let (status, body) = send(&council, &json!({"model": "other", "snapshot": id, "after": id}));
    assert_eq!(
        (status, param(&body)),
        (StatusCode::BAD_REQUEST, "model".to_owned()),
        "{body}"
    );

    let (status, body) = send(
        &council,
        &json!({"model": "toy", "snapshot": id, "after": id, "extra": 1}),
    );
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");

    let (status, body) = send(&council, &json!({"model": "toy", "snapshot": id}));
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");

    // The toy advertises no cartridge input, so nothing reads the store.
    let (status, body) = send(&council, &json!({"model": "toy", "snapshot": id, "after": id}));
    assert_eq!(
        (status, param(&body)),
        (StatusCode::BAD_REQUEST, "model".to_owned()),
        "{body}"
    );
    assert!(
        body["error"]["message"].as_str().unwrap().contains("nothing ran"),
        "{body}"
    );
}
