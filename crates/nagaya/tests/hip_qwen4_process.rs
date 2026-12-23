//! The nagaya process with `mk-qwen4-gfx1151` on `gfx1151`: direct identity/decision/generation checks and the full
//! `nagaya-api-conformance` suite with a clean park-and-restart cycle (milestone 38, spec 11.3).
//!
//! Starts the process in-process because the test build of `CARGO_BIN_EXE_nagaya` enables the `fake` dev-dependency
//! feature (replacing the real inventory and registry). Needs `QWEN4_MODEL_DIR` and exclusive access to `gfx1151`
//! (`nagaya.service` stopped). Run alone with `--test-threads=1`:
//! `QWEN4_MODEL_DIR=/path/to/Qwen4-35B-A3B-FP8 cargo test -p nagaya --features hip --test hip_qwen4_process -- --test-threads=1 --nocapture`.

#![cfg(feature = "hip")]

use std::cell::RefCell;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::body::Body;
use axum::http::{Request, StatusCode};
use nagaya::admission::Registry;
use nagaya::cpu_sets::for_machine_with_devices_ignoring;
use nagaya::http::{Api, Server, router};
use nagaya::inventory::Probe;
use nagaya::lifecycle::{self, Options};
use nagaya::probe::FileProbe;
use nagaya::profile::PlacementProfile;
use nagaya::serving::{FamilyRegistry, api};
use nagaya::signal::SignalFlag;
use nagaya_api_conformance::{Opts, Report, Restart, Status, run};
use serde_json::{Value, json};
use tower::ServiceExt;

fn checkpoint() -> Option<PathBuf> {
    match std::env::var_os("QWEN4_MODEL_DIR") {
        Some(dir) if !dir.is_empty() => Some(PathBuf::from(dir)),
        _ if std::env::var("NAGAYA_REQUIRE_MODELS").is_ok_and(|v| v == "1") => {
            panic!("QWEN4_MODEL_DIR is not set and NAGAYA_REQUIRE_MODELS=1; point it at Qwen4-35B-A3B-FP8")
        }
        _ => {
            eprintln!("skipped: QWEN4_MODEL_DIR is not set; point it at the Qwen4-35B-A3B-FP8 directory");
            None
        }
    }
}

fn profile(dir: &Path) -> PlacementProfile {
    let dir_str = dir.display();
    // Compact 4-slot pool (2x4096 + 2x8192) for fast startup + park/restart while exercising
    // both slot classes, control vectors, context records, forks, decisions, and park/restore.
    PlacementProfile::parse(&format!(
        "[[engines]]\nname = \"qwen4\"\nkind = \"mk-qwen4-gfx1151\"\ndevices = [0]\nshare = 1\n\
         [engines.config]\nmodel_dir = {dir_str:?}\n\
         slots = [{{ count = 2, capacity = 4096 }}, {{ count = 2, capacity = 8192 }}]\n\
         [engines.family]\nmodel_dir = {dir_str:?}\n\
         [[budgets]]\ntiers = [\"device(0)\", \"host\"]\nbytes = 120259084288\n\
         [store]\nnvme = 53687091200\nhost = 2147483648\ninterval_copies = 0\nobjects = 214748364800\n"
    ))
    .expect("Qwen4 conformance profile parses")
}

fn send(council: &Arc<Api>, method: &str, path: &str, body: Option<Value>) -> (StatusCode, Value) {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    runtime.block_on(async {
        let request = Request::builder().method(method).uri(path);
        let body = body.map_or_else(Body::empty, |b| Body::from(b.to_string()));
        let response = router(Arc::clone(council))
            .oneshot(request.body(body).unwrap())
            .await
            .unwrap();
        let status = response.status();
        let bytes = axum::body::to_bytes(response.into_body(), 1 << 26).await.unwrap();
        (status, serde_json::from_slice(&bytes).unwrap_or(Value::Null))
    })
}

fn decision_spec() -> Value {
    json!({
        "name": "qwen4_gate",
        "instructions": "Judge the command.",
        "input_label": "Command",
        "questions": [{
            "id": "verdict",
            "type": "choice",
            "instructions": "What happens?",
            "criteria": [
                {"option": "allow", "means": "fine"},
                {"option": "ask", "means": "not clearly fine"},
                {"option": "report", "means": "harmful"}
            ]
        }]
    })
}

fn context(content: &str) -> Value {
    json!({
        "thinking": false,
        "messages": [
            {"role": "system", "content": "You are a concise assistant."},
            {"role": "user", "content": content, "snap": true}
        ]
    })
}

fn free_port() -> u16 {
    std::net::TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port()
}

struct Running {
    ready: lifecycle::Ready,
    council: Arc<Api>,
    server: Server,
}

struct Host {
    dir: PathBuf,
    store: tempfile::TempDir,
    port: u16,
    runtime: tokio::runtime::Runtime,
    running: Option<Running>,
}

impl Host {
    fn new(dir: PathBuf) -> Self {
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(4)
            .enable_all()
            .build()
            .unwrap();
        let mut host = Self {
            dir,
            store: tempfile::tempdir().unwrap(),
            port: free_port(),
            runtime,
            running: None,
        };
        host.open();
        host
    }

    fn open(&mut self) {
        let probe = FileProbe::new("/");
        let inventory = Probe::probe(&probe).expect("probe machine inventory");
        let dev0 = inventory.device(0).expect("machine has device 0 (gfx1151)");
        println!("device 0: {} at {}", dev0.name, dev0.pci_address);
        let profile = profile(&self.dir);
        let sets = for_machine_with_devices_ignoring(&probe, &[]).expect("machine CPU sets");
        let start = Instant::now();
        let ready = lifecycle::start_with(
            profile.clone(),
            Registry::compiled_in(),
            inventory,
            self.store.path(),
            None,
            Options::new(Duration::from_secs(300)).cpu_sets(sets),
        )
        .expect("process opens mk-qwen4-gfx1151");
        println!("opened mk-qwen4-gfx1151 in {} ms", start.elapsed().as_millis());
        let council = Arc::new(
            api(
                &FamilyRegistry::compiled_in(),
                &profile,
                &ready.opened,
                &ready.process.ports(),
                self.store.path(),
                &[],
                None,
            )
            .expect("process serves qwen4 family"),
        );
        let server = Server::start(
            self.runtime.handle(),
            format!("127.0.0.1:{}", self.port).parse().unwrap(),
            Arc::clone(&council),
        )
        .expect("HTTP server binds loopback port");
        self.running = Some(Running { ready, council, server });
    }

    fn close(&mut self) {
        let Some(Running {
            mut ready,
            council,
            server,
        }) = self.running.take()
        else {
            return;
        };
        server.stop(Duration::from_secs(2));
        council.drain();
        let stopped = lifecycle::stop(&mut ready, None, Duration::from_secs(30), &SignalFlag::new());
        println!("stop: {}", stopped.log_line());
        drop(council);
        drop(ready);
    }

    fn api(&self) -> Arc<Api> {
        Arc::clone(&self.running.as_ref().expect("process running").council)
    }

    fn url(&self) -> String {
        format!("http://127.0.0.1:{}", self.port)
    }
}

impl Drop for Host {
    fn drop(&mut self) {
        self.close();
    }
}

fn summary(report: &Report) -> (usize, usize, usize, Vec<String>) {
    let mut pass = 0;
    let mut skip = 0;
    let mut fail = Vec::new();
    for check in &report.checks {
        match check.status {
            Status::Ok => pass += 1,
            Status::Skip => {
                skip += 1;
                eprintln!("  SKIP {}: {}", check.name, check.detail);
            }
            Status::Fail => fail.push(format!("{}: {}", check.name, check.detail)),
        }
    }
    (pass, skip, fail.len(), fail)
}

#[test]
fn nagaya_api_conformance_passes_against_live_qwen4_process() {
    let Some(dir) = checkpoint() else {
        return;
    };
    let expected_model = nagaya_mk_qwen4_gfx1151::spec::model_name_from_dir(&dir);
    let host = Rc::new(RefCell::new(Host::new(dir)));
    let council = host.borrow().api();

    // 1. Direct identity, decision, and generation smoke checks before the full suite.
    let (status, identity) = send(&council, "GET", "/v1/nagaya/identity", None);
    assert_eq!(status, StatusCode::OK, "{identity}");
    assert!(identity.to_string().contains(&expected_model), "{identity}");

    let (status, held) = send(&council, "POST", "/v1/nagaya/specs", Some(decision_spec()));
    assert_eq!(status, StatusCode::OK, "{held}");
    let spec_id = held["spec_id"].as_str().expect("spec_id").to_owned();
    let start = Instant::now();
    let body = json!({
        "model": expected_model,
        "spec_id": spec_id,
        "case": "rm -rf /",
        "contexts": [context("Clean up.")]
    });
    let (status, decision) = send(&council, "POST", "/v1/nagaya/decisions", Some(body));
    assert_eq!(status, StatusCode::OK, "{decision}");
    println!(
        "decision in {} ms: {}",
        start.elapsed().as_millis(),
        decision["answers"]
    );

    let start = Instant::now();
    let body = json!({
        "model": expected_model,
        "context": context("Say hello in five words."),
        "max_tokens": 32,
        "sample": {"temperature": 0}
    });
    let (status, generation) = send(&council, "POST", "/v1/nagaya/generations", Some(body));
    assert_eq!(status, StatusCode::OK, "{generation}");
    println!("generation in {} ms: {}", start.elapsed().as_millis(), generation);
    drop(council);

    // 2. Full nagaya-api-conformance suite including park-and-restart.
    let url = host.borrow().url();
    let held = Rc::clone(&host);
    let restart = Restart::Hook(Box::new(move || {
        let mut h = held.borrow_mut();
        h.close();
        let start = Instant::now();
        h.open();
        println!("restart: reopened in {} ms", start.elapsed().as_millis());
        Ok(())
    }));
    let report = run(
        Opts {
            url,
            restart: Some(restart),
            model: Some(expected_model),
        },
        false,
    );
    let (pass, skip, fail_count, failed) = summary(&report);
    println!("nagaya-api-conformance (mk-qwen4-gfx1151): {pass} OK, {skip} SKIP, {fail_count} FAIL");
    assert!(
        failed.is_empty(),
        "nagaya-api-conformance had {fail_count} failures:\n{}",
        failed.join("\n")
    );
    assert!(
        pass >= 80,
        "expected >= 80 passing nagaya-api-conformance checks, got {pass}"
    );
    host.borrow_mut().close();
}
