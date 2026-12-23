//! The Nagaya API routes over the toy model.

use std::collections::{HashSet, VecDeque};

use nagaya_api::canon::spec_id_of;
use nagaya_api::context::{Context, MediaCount, MediaUsage, Usage};
use nagaya_api::control::{
    ControlVector, ControlVectorContexts, ControlVectorRequest, ControlVectorResponse, MEDIA_TYPE,
};
use nagaya_api::decision::{
    DecisionIdentity, DecisionRequest, PoolMethod, PoolWeights, check_queue_schema, queue_call,
};
use nagaya_api::embeddings::{Embedding, EmbeddingsRequest, EmbeddingsResponse};
use nagaya_api::error::{ErrorBody, ErrorType};
use nagaya_api::generation::{
    GenerationRequest, OutputEvent, Phase as EventPhase, PreviewEvent, ProgressEvent, StreamEvent, TokenEvent,
};
use nagaya_api::identity::{ModelStatus, ServerIdentity};
use nagaya_api::layer_loop::Loop;
use nagaya_api::math::{self, Row, WeightSpec};
use nagaya_api::message::{Message, ToolCall};
use nagaya_api::objects::{Named, ObjectRef, objects_of};
use nagaya_api::pins::{PinsPut, is_owner};
use nagaya_api::reads::ReadsRequest;
use nagaya_api::record::Unresolved;
use nagaya_api::spec::{Question, QuestionKind, SpecRules, parse_spec};
use serde::de::DeserializeOwned;
use serde_json::{Map, Value, json};

use crate::state::{BYTES_PER_TOKEN, FakeModel, Keeps, Pins, Store, snapshot_id};
use nagaya_toy::control::{self as toy_control, LAYERS, WIDTH};
use nagaya_toy::embed;
use nagaya_toy::read;
use nagaya_toy::reply::{Call, Reply, ReplyParser, Step};
use nagaya_toy::{self as model, State, VOCAB};

pub const TEMPLATE: &str = "nagaya-toy-chat-3";

/// The longest case, in bytes.
const CASE_BYTES: usize = 65536;

/// The most inputs one embedding request may send.
const EMBED_INPUTS: u32 = 32;

/// The most contexts on each side of a control-vector request.
const CONTROL_CONTEXTS: u64 = 4;

pub enum Resp {
    Json(u16, Value),
    Empty(u16),
    /// A server-sent event stream: the events, then the end of the connection.
    Sse(Vec<StreamEvent>),
    /// An object's bytes, with its media type and other headers. A `HEAD` sends the headers only.
    Bytes {
        code: u16,
        mime: String,
        body: Vec<u8>,
        headers: Vec<(String, String)>,
    },
    /// A `308` to another path, such as a sealed part's object.
    Redirect(String),
}

/// The most replies one generation writes.
const REPLIES_PER_GENERATION: u64 = 8;

/// The spans of the toy's layers that a fake served model runs more than once: a span starts and
/// ends at any layer edge, runs up to 4 times, and adds at most 6 runs.
fn layer_loops() -> serde_json::Value {
    json!({"layers": LAYERS, "bounds": (0..=LAYERS).collect::<Vec<_>>(), "count": 4, "extra_runs": 6})
}

/// The counts of cycles of a fake served model that declares `cycles`, over layers 1 to 2 of the
/// toy's 4: from 1 to 5 cycles, 3 by default.
const CYCLES: nagaya_api::cycles::Cycles = nagaya_api::cycles::Cycles {
    min: 1,
    max: 5,
    default: 3,
    start: 1,
    end: 3,
};

fn err(status: u16, kind: &str, message: impl Into<String>, param: Option<&str>) -> Resp {
    let mut e = json!({"type": kind, "message": message.into()});
    if let Some(p) = param {
        e["param"] = json!(p);
    }
    Resp::Json(status, json!({"error": e}))
}

fn bad(message: impl Into<String>) -> Resp {
    err(400, "invalid_request", message, None)
}

fn bad_param(param: &str, message: impl Into<String>) -> Resp {
    err(400, "invalid_request", message, Some(param))
}

/// The `400` for a request header the server cannot read.
pub fn refuse_header(name: &str, message: String) -> Resp {
    err(400, "invalid_request", message, Some(name))
}

/// The `413` for a body past what the server reads, sent before the body is read.
pub fn refuse_size(declared: u64, limit: u64) -> Resp {
    err(
        413,
        "too_large",
        format!(
            "nothing ran: the body is {} bytes; the server reads at most {} (object_bytes, or 16 MiB for JSON)",
            declared, limit
        ),
        Some("object_bytes"),
    )
}

fn not_found(message: impl Into<String>) -> Resp {
    err(404, "not_found", message, None)
}

/// A content id from a path, or the `400` that names it: the server never looks up a short form
/// or a prefix.
fn path_id(id: &str) -> Result<String, Resp> {
    match nagaya_api::content_id_problem(id) {
        None => Ok(id.to_string()),
        Some(problem) => Err(bad_param("id", format!("nothing was looked up: {}", problem))),
    }
}

/// An owner from a path, or the `400` that names it.
fn path_owner(owner: &str) -> Result<String, Resp> {
    let owner = unescape(owner);
    if is_owner(&owner) {
        Ok(owner)
    } else {
        Err(bad_param(
            "owner",
            format!(
                "nothing changed: the owner {:?} is not printable text of 1 to 128 characters without a slash",
                owner
            ),
        ))
    }
}

fn invalid(e: nagaya_api::Invalid) -> Resp {
    match e.param {
        Some(p) => bad_param(&p, e.message),
        None => bad(e.message),
    }
}

fn context_full(prompt: usize, limit: usize) -> Resp {
    Resp::Json(
        413,
        json!({"error": {"type": "context_full", "message": format!("the prompt is {} tokens; context_tokens is {}", prompt, limit),
                         "prompt_tokens": prompt, "context_tokens": limit}}),
    )
}

/// The `413` for a context, or a context and a raw read's suffix, past `context_tokens`.
fn too_long(what: &str, n: usize, limit: usize) -> Resp {
    err(
        413,
        "too_large",
        format!(
            "nothing ran: the {} is {} tokens; context_tokens is {}; shorten the context",
            what, n, limit
        ),
        Some("context_tokens"),
    )
}

/// Decodes a request body. A missing or unknown member, or a `continue` that is not a boolean, is
/// a `400` that names it in `param`.
fn parse<T: DeserializeOwned>(body: &[u8], what: &str) -> Result<T, Resp> {
    serde_json::from_slice(body).map_err(|e| {
        let text = e.to_string();
        let field = nagaya_api::error::decode_param(&text);
        let message = format!("nothing ran: the {} body does not decode: {}", what, text);
        match field {
            Some(f) => bad_param(&f, message),
            None => bad(message),
        }
    })
}

fn unescape(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'%'
            && let Some(v) = s.get(i + 1..i + 3).and_then(|h| u8::from_str_radix(h, 16).ok())
        {
            out.push(v);
            i += 3;
            continue;
        }
        out.push(b[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// A served model's `weight_hash`, from its seed.
fn weight_hash(m: &FakeModel) -> String {
    format!("0x{:016X}", m.seed)
}

/// The identity fields a served model's numbers depend on.
fn identity_of(m: &FakeModel) -> Value {
    let template = if m.embeds { embed::TEMPLATE } else { TEMPLATE };
    json!({"model": m.name, "weight_hash": weight_hash(m), "tokenizer_hash": "bytes-v1", "template": template,
           "engine": format!("nagaya-api-fake:{}", env!("CARGO_PKG_VERSION"))})
}

pub fn identity(store: &Store) -> Value {
    let models: Vec<Value> = store
        .cfg
        .models
        .iter()
        .map(|m| {
            let mut v = identity_of(m);
            v["aliases"] = json!(m.aliases);
            v["status"] = json!(m.status);
            v["device"] = json!("cpu");
            if m.embeds {
                // A served model that only embeds has no text replies, no decision limits, and no snapshot.
                v["limits"] = json!({"context_tokens": store.cfg.embed_tokens, "decision_context_tokens": 0, "snapshot_bytes": 0, "contexts_per_decision": 0, "default_timeout_ms": 30000});
                v["capabilities"] = json!(["embed", "dry_run"]);
                v["media"] = json!({"inputs": [], "outputs": [], "text_replies": false});
                v["embeddings"] = json!({"tasks": embed::TASKS.iter().map(|(t, _)| *t).collect::<Vec<_>>(), "dimensions": embed::DIMENSIONS, "inputs_per_request": EMBED_INPUTS});
                return v;
            }
            v["limits"] = json!({"context_tokens": store.cfg.context_tokens, "decision_context_tokens": store.cfg.decision_context_tokens,
                                 "snapshot_bytes": BYTES_PER_TOKEN, "contexts_per_decision": 8, "default_timeout_ms": 30000});
            v["capabilities"] = json!(["reads", "generate", "continuation", "dry_run", "leave_one_out", "replies"]);
            v["limits"]["replies_per_generation"] = json!(REPLIES_PER_GENERATION);
            if m.thinks {
                v["capabilities"].as_array_mut().expect("an array").push(json!("thinking"));
            }
            if m.controls {
                v["capabilities"].as_array_mut().expect("an array").push(json!("control_vectors"));
                v["limits"]["control_vector_contexts"] = json!(CONTROL_CONTEXTS);
            }
            if m.loops {
                v["capabilities"].as_array_mut().expect("an array").push(json!("layer_loops"));
                v["layer_loops"] = layer_loops();
            }
            if m.cycles {
                v["capabilities"].as_array_mut().expect("an array").push(json!("cycles"));
                v["cycles"] = serde_json::to_value(CYCLES).expect("cycles are JSON");
            }
            if !store.cfg.media_inputs.is_empty() || !store.cfg.media_outputs.is_empty() {
                v["media"] = json!({"inputs": store.cfg.media_inputs, "outputs": store.cfg.media_outputs});
            }
            v
        })
        .collect();
    json!({
        "models": models,
        "limits": {"case_bytes": CASE_BYTES, "choice_options": 26, "questions_per_spec": 16, "pin_bytes": store.cfg.pin_bytes, "context_records": store.cfg.context_records,
                   "object_bytes": store.cfg.object_bytes, "keep_bytes": store.cfg.keep_bytes},
        "capabilities": ["pins", "objects"],
        "extensions": [],
    })
}

/// Refuses an object that served model `m` does not read, a `400`, or that the server does not
/// hold, a `404`. Each error names the member, such as `messages[1].content[0]`.
fn check_objects(store: &Store, m: &FakeModel, objects: &[Named]) -> Result<(), Resp> {
    let id: ServerIdentity = serde_json::from_value(identity(store)).expect("the fake's identity decodes");
    let served = id
        .models
        .iter()
        .find(|s| s.model == m.name)
        .expect("identity lists the config's models");
    nagaya_api::objects::check_reads(served, objects).map_err(invalid)?;
    for Named { at, object: o, .. } in objects {
        match store.objects.get(&o.id) {
            Some((held, _)) if *held != o.mime => {
                return Err(bad_param(
                    at,
                    format!(
                        "nothing ran: {} names {} as {}, but the server holds it as {}; send the media type of its put",
                        at, o.id, o.mime, held
                    ),
                ));
            }
            Some(_) => {}
            None => {
                return Err(err(
                    404,
                    "not_found",
                    format!(
                        "nothing ran: {} names {}, which the server does not hold; PUT the object, then send the request again",
                        at, o.id
                    ),
                    Some(at),
                ));
            }
        }
    }
    Ok(())
}

/// What a request read and wrote that is not text, or `None` when it read and wrote text only.
fn media_usage(store: &Store, read: &[Named], written: &[u64]) -> Option<MediaUsage> {
    if read.is_empty() && written.is_empty() {
        return None;
    }
    let bytes = |id: &str| store.objects.get(id).map_or(0, |(_, b)| b.len() as u64);
    // Each distinct object counts once, however many parts name it.
    let distinct: HashSet<&str> = read.iter().map(|n| n.object.id.as_str()).collect();
    Some(MediaUsage {
        read: MediaCount {
            objects: distinct.len() as u64,
            bytes: distinct.iter().map(|id| bytes(id)).sum(),
            ..Default::default()
        },
        written: MediaCount {
            objects: written.len() as u64,
            bytes: written.iter().sum(),
            ..Default::default()
        },
    })
}

/// The bytes the toy writes for an output: a BLAKE3 stream of the served model's seed, the sample
/// seed, the media type, and the prompt, so the same request writes the same bytes.
fn output_bytes(m: &FakeModel, seed: u64, mime: &str, prompt: &[u32], n: usize) -> Vec<u8> {
    let mut h = blake3::Hasher::new_derive_key("nagaya-api-fake output v1");
    h.update(&m.seed.to_le_bytes());
    h.update(&seed.to_le_bytes());
    h.update(mime.as_bytes());
    for t in prompt {
        h.update(&t.to_le_bytes());
    }
    let mut out = vec![0u8; n];
    h.finalize_xof().fill(&mut out);
    out
}

/// Served model `m` as identity lists it.
fn served(store: &Store, m: &FakeModel) -> nagaya_api::identity::ServedModel {
    let id: ServerIdentity = serde_json::from_value(identity(store)).expect("the fake's identity decodes");
    id.models
        .into_iter()
        .find(|s| s.model == m.name)
        .expect("identity lists the config's models")
}

/// Refuses `thinking: true` in a context of a served model without `thinking`, a `400` naming
/// `thinking`, or `contexts[k].thinking` for a request with several contexts.
fn check_thinking(store: &Store, m: &FakeModel, contexts: &[&Context], several: bool) -> Result<(), Resp> {
    let served = served(store, m);
    for (k, c) in contexts.iter().enumerate() {
        if let Err(e) = c.check_thinking(&served) {
            let param = if several {
                format!("contexts[{}].thinking", k)
            } else {
                "thinking".to_string()
            };
            return Err(bad_param(&param, e.message));
        }
    }
    Ok(())
}

/// How the toy reads a context: its control list, each item's op, strength, and vector, its
/// layer loop, and the count of cycles it runs.
#[derive(Default)]
struct Steer {
    items: Vec<toy_control::LayeredItem>,
    layer_loop: Option<Loop>,
    /// The count that runs: the context's `cycles`, or the default. `None` on a model with none.
    cycles: Option<u32>,
}

/// The count of cycles that runs for a context on model `m`: the context's, or the default. `None`
/// when `m` declares no cycles.
fn cycles_of(m: &FakeModel, c: &Context) -> Option<u32> {
    m.cycles.then(|| CYCLES.resolve(c.cycles))
}

/// The key of a context's control list, loop, and count of cycles, which its snapshot ids hash:
/// empty for the plain model. Equal lists with equal loops and equal counts have equal keys. The
/// count that runs is hashed, so the default count and no count have one key, and the default
/// count adds nothing to the key.
fn control_key(m: &FakeModel, c: &Context) -> String {
    let items: String = c
        .control
        .iter()
        .map(|i| {
            format!(
                "{} {:?} {:016x} {};",
                i.vector,
                i.op,
                i.strength.to_bits(),
                i.layers
                    .iter()
                    .flatten()
                    .map(|(l, m)| format!("{}:{:016x}", l, m.to_bits()))
                    .collect::<Vec<_>>()
                    .join(",")
            )
        })
        .collect();
    let items = match c.layer_loop {
        None => items,
        Some(l) => format!("{}loop {} {} {};", items, l.start, l.end, l.count),
    };
    match cycles_of(m, c) {
        Some(n) if n != CYCLES.default => format!("{}cycles {};", items, n),
        _ => items,
    }
}

/// Reads each context's control list, checking it in the contract's order: `control_vectors` on
/// the served model, then each item's object: its media type, that the server holds it, that it
/// is a control vector, and that it fits. An error names the member, under `contexts[k].` for a
/// request with several contexts.
fn steer_of(store: &Store, m: &FakeModel, contexts: &[&Context], several: bool) -> Result<Vec<Steer>, Resp> {
    let served = served(store, m);
    let under = |k: usize| {
        if several {
            format!("contexts[{}].", k)
        } else {
            String::new()
        }
    };
    for (k, c) in contexts.iter().enumerate() {
        if let Err(e) = c.check_control(&served) {
            return Err(bad_param(&format!("{}control", under(k)), e.message));
        }
        if let Err(e) = c.check_loop(&served) {
            return Err(bad_param(
                &format!("{}{}", under(k), e.param.as_deref().unwrap_or("loop")),
                e.message,
            ));
        }
        if let Err(e) = c.check_cycles(&served).and_then(|()| c.check_members()) {
            return Err(bad_param(&format!("{}cycles", under(k)), e.message));
        }
    }
    let mut out = Vec::new();
    for (k, c) in contexts.iter().enumerate() {
        let mut steer = Steer {
            items: Vec::new(),
            layer_loop: c.layer_loop,
            cycles: cycles_of(m, c),
        };
        for (i, item) in c.control.iter().enumerate() {
            let at = format!("{}control[{}].vector", under(k), i);
            let id = item.vector.as_str();
            let bytes = match store.objects.get(id) {
                Some((mime, _)) if mime != MEDIA_TYPE => {
                    return Err(bad_param(
                        &at,
                        format!(
                            "nothing ran: {} names {}, which the server holds as {}, not {}; put the control vector as {}",
                            at, id, mime, MEDIA_TYPE, MEDIA_TYPE
                        ),
                    ));
                }
                Some((_, bytes)) => bytes,
                None => {
                    return Err(err(
                        404,
                        "not_found",
                        format!(
                            "nothing ran: {} names {}, which the server does not hold; PUT the control vector, then send the request again",
                            at, id
                        ),
                        Some(&at),
                    ));
                }
            };
            let v = ControlVector::parse(bytes).map_err(|e| {
                bad_param(
                    &at,
                    format!("nothing ran: {} names {}, which is not a control vector: {}", at, id, e),
                )
            })?;
            v.check_fits(&weight_hash(m), LAYERS, WIDTH).map_err(|e| {
                bad_param(
                    &at,
                    format!("nothing ran: {} names {}, which does not fit {}: {}", at, id, m.name, e),
                )
            })?;
            steer.items.push((item.op, item.strength, item.layers.clone(), v));
        }
        out.push(steer);
    }
    Ok(out)
}

/// Each control vector the contexts name, for `usage.media`.
fn vectors_in(contexts: &[&Context]) -> Vec<Named> {
    contexts
        .iter()
        .flat_map(|c| {
            c.control.iter().map(|i| Named {
                at: String::new(),
                object: ObjectRef {
                    id: i.vector.to_string(),
                    mime: MEDIA_TYPE.into(),
                },
                assistant: false,
            })
        })
        .collect()
}

/// The logits at model state `st` under a control list, a layer loop, and a count of cycles.
fn logits_of(st: State, steer: &Steer) -> [f64; VOCAB] {
    let st = steer.layer_loop.map_or(st, |l| st.looped(l.start, l.end, l.count));
    let st = steer
        .cycles
        .map_or(st, |n| st.cycled(CYCLES.start, CYCLES.end, n, CYCLES.default));
    toy_control::logits_by_layer(st, &steer.items)
}

/// The objects of each context of a request with several, named `contexts[k].messages[i]...`.
fn objects_in(contexts: &[Context]) -> Vec<Named> {
    contexts
        .iter()
        .enumerate()
        .flat_map(|(k, c)| {
            objects_of(&c.messages).into_iter().map(move |n| Named {
                at: format!("contexts[{}].{}", k, n.at),
                ..n
            })
        })
        .collect()
}

/// The served model a request names, or the `400` or `503` that refuses it.
fn route(store: &Store, model: &str) -> Result<FakeModel, Resp> {
    let id: ServerIdentity = serde_json::from_value(identity(store)).expect("the fake's identity decodes");
    let m = id.route(model).map_err(invalid)?;
    if m.status != ModelStatus::Ready {
        return Err(Resp::Json(
            503,
            serde_json::to_value(ErrorBody::unavailable(m)).unwrap(),
        ));
    }
    let f = store
        .cfg
        .models
        .iter()
        .find(|f| f.name == m.model)
        .cloned()
        .expect("identity lists the config's models");
    if f.embeds {
        return Err(bad_param(
            "model",
            format!(
                "nothing ran: model {} only embeds and has no text replies; send POST /v1/nagaya/embeddings, or name a model that reads contexts",
                f.name
            ),
        ));
    }
    Ok(f)
}

pub fn handle(store: &mut Store, method: &str, path: &str, headers: &[(String, String)], body: &[u8]) -> Resp {
    store.expire_pins();
    // http.rs joins a repeated field into one value.
    let header = |name: &str| headers.iter().find(|(k, _)| k == name).map(|(_, v)| v.as_str());
    let Some(rest) = path.strip_prefix("/v1/nagaya/") else {
        return not_found("unknown route");
    };
    let parts: Vec<&str> = rest.split('/').collect();
    if let ("POST", [name @ ("contexts" | "decisions" | "reads" | "generations" | "control-vectors")]) =
        (method, parts.as_slice())
    {
        return with_records(store, name, body);
    }
    match (method, parts.as_slice()) {
        ("GET", ["identity"]) => Resp::Json(200, identity(store)),
        ("GET", ["contexts", id]) => match path_id(&unescape(id)) {
            Ok(id) => match store.record(&id) {
                Some(context) => Resp::Json(200, json!({"id": id, "context": context})),
                None => not_found(format!("no context record {}", id)),
            },
            Err(r) => r,
        },
        ("GET", ["snapshots", id]) => match path_id(&unescape(id)) {
            Ok(id) => snapshot_route(store, &id),
            Err(r) => r,
        },
        ("PUT", ["pins", owner]) => pins_put(store, &unescape(owner), body),
        ("GET", ["pins", owner]) => match path_owner(owner) {
            Ok(owner) => match store.pins.get(&owner) {
                Some(p) => Resp::Json(
                    200,
                    json!({"owner": owner, "snapshots": p.snapshots, "contexts": p.contexts, "expires_in_s": store.expires_in(p.expires)}),
                ),
                None => not_found(format!("{} pins nothing", owner)),
            },
            Err(r) => r,
        },
        ("DELETE", ["pins", owner]) => {
            let owner = match path_owner(owner) {
                Ok(o) => o,
                Err(r) => return r,
            };
            if store.pins.remove(&owner).is_none() {
                return not_found(format!("{} pins nothing", owner));
            }
            store.save();
            Resp::Empty(204)
        }
        ("PUT", ["objects", id]) => objects_put(store, &unescape(id), header("content-type"), body),
        ("GET" | "HEAD", ["objects", id]) if unescape(id).starts_with("pending:") => {
            match store.pending.get(&unescape(id)) {
                Some(sealed) => Resp::Redirect(format!("/v1/nagaya/objects/{}", sealed)),
                None => match nagaya_api::ids::pending_id_problem(&unescape(id)) {
                    Some(p) => bad_param("id", format!("nothing was looked up: {}", p)),
                    None => not_found(format!("no part is pending as {}", unescape(id))),
                },
            }
        }
        ("GET" | "HEAD", ["objects", id]) => objects_get(store, &unescape(id), header("range")),
        ("PUT", ["keeps", owner]) => keeps_put(store, &unescape(owner), body),
        ("GET", ["keeps", owner]) => match path_owner(owner) {
            Ok(owner) => match store.keeps.get(&owner) {
                Some(k) => Resp::Json(
                    200,
                    json!({"owner": owner, "objects": k.objects, "expires_in_s": store.expires_in(k.expires)}),
                ),
                None => not_found(format!("{} keeps nothing", owner)),
            },
            Err(r) => r,
        },
        ("DELETE", ["keeps", owner]) => {
            let owner = match path_owner(owner) {
                Ok(o) => o,
                Err(r) => return r,
            };
            if store.keeps.remove(&owner).is_none() {
                return not_found(format!("{} keeps nothing", owner));
            }
            store.save();
            Resp::Empty(204)
        }
        ("POST", ["specs"]) => specs_post(store, body),
        ("GET", ["specs"]) => Resp::Json(
            200,
            json!({"specs": store.specs.iter().map(|(id, s)| held_spec(id, s)).collect::<Vec<_>>()}),
        ),
        ("GET", ["specs", id]) => match path_id(&unescape(id)) {
            Ok(id) => match store.specs.get(&id) {
                Some(s) => Resp::Json(200, held_spec(&id, s)),
                None => not_found(format!("no held spec {}", id)),
            },
            Err(r) => r,
        },
        ("DELETE", ["specs", id]) => {
            let id = match path_id(&unescape(id)) {
                Ok(id) => id,
                Err(r) => return r,
            };
            if store.specs.shift_remove(&id).is_none() {
                return not_found(format!("no held spec {}", id));
            }
            store.save();
            Resp::Empty(204)
        }
        ("POST", ["embeddings"]) => embeddings(store, body),
        _ => not_found("unknown route"),
    }
}

// ---- context records

/// Serves a route that reads contexts. It makes each context that names a `parent` whole before
/// the route decodes the body, so the route reads whole contexts only. After a response that
/// read them, it holds the record of each context, and it names the record of a build and of a
/// generation in `context`.
fn with_records(store: &mut Store, name: &str, body: &[u8]) -> Resp {
    let Ok(mut v) = serde_json::from_slice::<Value>(body) else {
        return to_route(store, name, body);
    };
    // Only a generation continues an open message.
    let close = name != "generations";
    let records = std::cell::RefCell::new(&mut *store);
    match nagaya_api::resolve_request(&mut v, close, &|id| records.borrow_mut().record(id.as_str())) {
        Ok(()) => {}
        Err(Unresolved::Invalid(e)) => return invalid(e),
        Err(Unresolved::NotHeld { param, id }) => {
            return err(404, "not_found", Unresolved::not_held_message(&id), Some(&param));
        }
    }
    if name == "generations" {
        // The seed of reply 0 of a request with no seed: the fake takes it from the request, so a
        // request replays.
        let first = || u64::from_le_bytes(blake3::hash(body).as_bytes()[..8].try_into().expect("8 bytes"));
        match nagaya_api::replies::split(&v, REPLIES_PER_GENERATION, first) {
            Err(e) => return invalid(e),
            Ok(Some(split)) => return several(store, &split),
            Ok(None) => {}
        }
    }
    one(store, name, &v)
}

/// Runs each reply of a request with several replies as a plain generation, in order, and joins
/// them. The replies after the first start from the snapshots of the ones before, so a context
/// that they share is fed once.
fn several(store: &mut Store, split: &nagaya_api::replies::Split) -> Resp {
    let mut dones = Vec::new();
    for (i, request) in split.requests.iter().enumerate() {
        match one(store, "generations", request) {
            Resp::Json(200, done) => dones.push(serde_json::from_value(done).expect("the fake's done decodes")),
            Resp::Json(code, mut e) => {
                if !split.forks
                    && let Some(param) = e["error"]["param"]
                        .as_str()
                        .map(|p| nagaya_api::replies::param_in(p, i))
                {
                    e["error"]["param"] = json!(param);
                }
                return Resp::Json(code, e);
            }
            other => return other,
        }
    }
    Resp::Json(200, nagaya_api::replies::join(split, &dones))
}

/// Serves one request whose contexts are whole, and holds their records.
fn one(store: &mut Store, name: &str, v: &Value) -> Resp {
    let whole = serde_json::to_vec(v).expect("a JSON value writes");
    let mut resp = to_route(store, name, &whole);
    let read: Vec<Context> = ["context"]
        .iter()
        .filter_map(|k| v.get(*k))
        .chain(
            ["contexts", "positive", "negative"]
                .iter()
                .filter_map(|k| v.get(*k))
                .filter_map(Value::as_array)
                .flatten(),
        )
        .filter_map(|c| serde_json::from_value(c.clone()).ok())
        .collect();
    match &mut resp {
        Resp::Json(200, out) if name == "contexts" => {
            if out["dry_run"] != json!(true) {
                out["context"] = json!(store.hold_record(&read[0]));
            }
        }
        Resp::Json(200, out) if name == "generations" => {
            store.hold_record(&read[0]);
            let done: nagaya_api::generation::GenerationDone =
                serde_json::from_value(out.clone()).expect("the fake's done decodes");
            out["context"] = json!(store.hold_record(&nagaya_api::with_reply(&read[0], &done)));
        }
        Resp::Sse(events) => {
            store.hold_record(&read[0]);
            if let Some(StreamEvent::Done(done)) = events.last_mut() {
                let id = store.hold_record(&nagaya_api::with_reply(&read[0], done));
                done.context = Some(nagaya_api::ContextId::parse(id).expect("a context id"));
            }
        }
        Resp::Json(200, _) => {
            for c in &read {
                store.hold_record(c);
            }
        }
        _ => return resp,
    }
    store.save();
    resp
}

fn to_route(store: &mut Store, name: &str, body: &[u8]) -> Resp {
    match name {
        "contexts" => build_route(store, body),
        "decisions" => decisions(store, body),
        "reads" => reads(store, body),
        "generations" => generations(store, body),
        _ => control_vectors(store, body),
    }
}

// ---- objects and keeps

fn objects_put(store: &mut Store, id: &str, content_type: Option<&str>, body: &[u8]) -> Resp {
    if let Err(r) = path_id(id) {
        return r;
    }
    if body.len() as u64 > store.cfg.object_bytes {
        return err(
            413,
            "too_large",
            format!(
                "nothing is held: the object is {} bytes; object_bytes is {}",
                body.len(),
                store.cfg.object_bytes
            ),
            Some("object_bytes"),
        );
    }
    if let Err(e) = nagaya_api::objects::check_put(id, content_type, body) {
        return invalid(e);
    }
    let code = if store.objects.contains_key(id) { 200 } else { 201 };
    let mime = store
        .objects
        .entry(id.to_string())
        .or_insert_with(|| (content_type.unwrap_or_default().to_string(), body.to_vec()))
        .0
        .clone();
    Resp::Json(code, json!({"id": id, "mime": mime, "bytes": body.len()}))
}

fn objects_get(store: &Store, id: &str, range: Option<&str>) -> Resp {
    let id = match path_id(id) {
        Ok(id) => id,
        Err(r) => return r,
    };
    let Some((mime, bytes)) = store.objects.get(&id) else {
        return not_found(format!("no object {} is held; PUT it again", id));
    };
    let len = bytes.len() as u64;
    match nagaya_api::objects::byte_range(range, len) {
        nagaya_api::objects::ByteRange::Whole => Resp::Bytes {
            code: 200,
            mime: mime.clone(),
            body: bytes.clone(),
            headers: vec![],
        },
        nagaya_api::objects::ByteRange::Part { start, end } => Resp::Bytes {
            code: 206,
            mime: mime.clone(),
            body: bytes[start as usize..=end as usize].to_vec(),
            headers: vec![("Content-Range".into(), format!("bytes {}-{}/{}", start, end, len))],
        },
        nagaya_api::objects::ByteRange::Unsatisfiable => err(
            416,
            "invalid_request",
            format!(
                "nothing was read: the range `{}` starts past the end of the {} bytes of {}",
                range.unwrap_or(""),
                len,
                id
            ),
            Some("range"),
        ),
    }
}

fn keeps_put(store: &mut Store, owner: &str, body: &[u8]) -> Resp {
    if !is_owner(owner) {
        return bad_param(
            "owner",
            "nothing is kept: an owner is printable text of up to 128 characters, without a slash",
        );
    }
    let req: nagaya_api::objects::KeepsPut = match parse(body, "keeps") {
        Ok(r) => r,
        Err(r) => return r,
    };
    if let Err(e) = req.validate() {
        return invalid(e);
    }
    let held: Vec<bool> = req.objects.iter().map(|id| store.objects.contains_key(id)).collect();
    let ids: Vec<String> = req
        .objects
        .iter()
        .zip(&held)
        .filter(|(_, h)| **h)
        .map(|(i, _)| i.clone())
        .collect();
    let mut all: HashSet<&String> = store
        .keeps
        .iter()
        .filter(|(o, _)| o.as_str() != owner)
        .flat_map(|(_, k)| k.objects.iter())
        .collect();
    all.extend(ids.iter());
    let total: u64 = all
        .iter()
        .filter_map(|id| store.objects.get(*id))
        .map(|(_, b)| b.len() as u64)
        .sum();
    if !ids.is_empty() && total > store.cfg.keep_bytes {
        return err(
            413,
            "too_large",
            format!(
                "nothing is kept: the kept objects would be {} bytes; keep_bytes is {}",
                total, store.cfg.keep_bytes
            ),
            Some("keep_bytes"),
        );
    }
    let objects: Vec<Value> = req
        .objects
        .iter()
        .zip(&held)
        .map(|(id, h)| json!({"id": id, "held": h}))
        .collect();
    let expires_in = if ids.is_empty() {
        store.keeps.remove(owner);
        Value::Null
    } else {
        let expires = store.now() + req.ttl_s;
        store.keeps.insert(owner.to_string(), Keeps { objects: ids, expires });
        json!(req.ttl_s)
    };
    store.save();
    Resp::Json(
        200,
        json!({"owner": owner, "objects": objects, "expires_in_s": expires_in}),
    )
}

// ---- specs

fn held_spec(id: &str, spec: &Value) -> Value {
    json!({"spec_id": id, "spec": spec})
}

fn rules() -> SpecRules {
    SpecRules::default()
}

fn specs_post(store: &mut Store, body: &[u8]) -> Resp {
    let v: Value = match parse(body, "spec") {
        Ok(v) => v,
        Err(r) => return r,
    };
    if let Err(e) = parse_spec(&v, &rules()) {
        return invalid(e);
    }
    let id = match spec_id_of(&v) {
        Ok(id) => id,
        Err(e) => return bad(e),
    };
    store.specs.insert(id.clone(), v.clone());
    store.save();
    Resp::Json(200, held_spec(&id, &v))
}

// ---- snapshots and builds

struct Built {
    /// The context's tokens, without a generation prompt.
    tokens: Vec<u32>,
    cuts: Vec<(String, model::Cut)>,
    head: String,
    kept: usize,
    from: Option<String>,
}

impl Built {
    fn infos(&self, store: &Store) -> Vec<Value> {
        self.cuts
            .iter()
            .map(|(id, c)| json!({"id": id, "message": c.message, "tokens": c.tokens, "tier": "host", "bytes": store.own_tokens(id) as u64 * BYTES_PER_TOKEN}))
            .collect()
    }
}

/// Renders a context and builds it on served model `m`: starts from the longest snapshot of `m`
/// held whose tokens begin it, and holds a snapshot at each boundary and at the end unless `dry_run`.
fn build(store: &mut Store, m: &FakeModel, c: &Context, dry_run: bool) -> Built {
    let r = model::render(&c.tools, c.thinking, &c.messages, false);
    let key = control_key(m, c);
    let mut counts = Vec::new();
    let mut cuts = Vec::new();
    for cut in &r.cuts {
        counts.push(cut.tokens);
        cuts.push((snapshot_id(m, &key, &r.tokens[..cut.tokens], &counts), *cut));
    }
    let head = cuts.last().unwrap().0.clone();
    // The longest held snapshot whose tokens begin the context: a boundary of this context, or
    // the head a generation held after its reply.
    let n = r.end;
    let best = store
        .snaps
        .iter()
        .filter(|(_, s)| {
            s.model == m.name && s.control == key && s.tokens.len() <= n && r.tokens.starts_with(&s.tokens)
        })
        .max_by(|a, b| a.1.tokens.len().cmp(&b.1.tokens.len()).then(b.0.cmp(a.0)));
    let (kept, from) = best.map_or((0, None), |(id, s)| (s.tokens.len(), Some(id.clone())));
    if !dry_run {
        let mut parent = None;
        for (id, cut) in &cuts {
            store.hold(id.clone(), &m.name, &key, &r.tokens[..cut.tokens], parent);
            parent = Some(id.clone());
        }
    }
    Built {
        tokens: r.tokens,
        cuts,
        head,
        kept,
        from,
    }
}

fn build_route(store: &mut Store, body: &[u8]) -> Resp {
    let req: nagaya_api::ContextBuild = match parse(body, "context") {
        Ok(r) => r,
        Err(r) => return r,
    };
    let m = match route(store, &req.model) {
        Ok(m) => m,
        Err(r) => return r,
    };
    if let Err(e) = req
        .validate()
        .and_then(|_| model::check_open(&req.context.tools, req.context.thinking, &req.context.messages))
    {
        return invalid(e);
    }
    if let Err(r) = check_thinking(store, &m, &[&req.context], false) {
        return r;
    }
    if let Err(r) = check_objects(store, &m, &objects_of(&req.context.messages)) {
        return r;
    }
    if let Err(r) = steer_of(store, &m, &[&req.context], false) {
        return r;
    }
    let dry_run = req.dry_run.unwrap_or(false);
    let limit = store.cfg.context_tokens;
    let n = model::render(&req.context.tools, req.context.thinking, &req.context.messages, false).end;
    if n > limit {
        return too_long("context", n, limit);
    }
    let b = build(store, &m, &req.context, dry_run);
    let snapshots = if dry_run { vec![] } else { b.infos(store) };
    let read = [objects_of(&req.context.messages), vectors_in(&[&req.context])].concat();
    let usage = Usage {
        prompt: n as u64,
        kept: b.kept as u64,
        fed: (n - b.kept) as u64,
        completion: 0,
        reasoning: 0,
        media: media_usage(store, &read, &[]),
    };
    Resp::Json(
        200,
        json!({"model": m.name, "head": b.head, "usage": usage, "from": b.from, "dry_run": dry_run, "snapshots": snapshots}),
    )
}

fn snapshot_route(store: &Store, id: &str) -> Resp {
    let Some(s) = store.snaps.get(id) else {
        return not_found(format!("no snapshot {}", id));
    };
    let pins: Vec<Value> = store
        .pins
        .iter()
        .filter(|(_, p)| p.snapshots.iter().any(|x| x == id))
        .map(|(o, p)| json!({"owner": o, "expires_in_s": store.expires_in(p.expires)}))
        .collect();
    Resp::Json(
        200,
        json!({"id": id, "model": s.model, "tokens": s.tokens.len(), "tier": "host", "bytes": store.own_tokens(id) as u64 * BYTES_PER_TOKEN, "pins": pins}),
    )
}

fn pins_put(store: &mut Store, owner: &str, body: &[u8]) -> Resp {
    if !is_owner(owner) {
        return bad_param(
            "owner",
            "an owner is printable text of up to 128 characters, without a slash",
        );
    }
    let req: PinsPut = match parse(body, "pins") {
        Ok(r) => r,
        Err(r) => return r,
    };
    if let Err(e) = req.validate() {
        return invalid(e);
    }
    let contexts: Vec<Value> = req
        .contexts
        .iter()
        .map(|id| json!({"id": id, "held": store.records.contains_key(id)}))
        .collect();
    let records: Vec<String> = req
        .contexts
        .iter()
        .filter(|id| store.records.contains_key(*id))
        .cloned()
        .collect();
    let held: Vec<bool> = req.snapshots.iter().map(|id| store.has(id)).collect();
    let ids: Vec<String> = req
        .snapshots
        .iter()
        .zip(&held)
        .filter(|(_, h)| **h)
        .map(|(i, _)| i.clone())
        .collect();
    if store.bytes_of_closure(&ids) > store.cfg.pin_bytes {
        return err(
            413,
            "too_large",
            "the snapshots these pins keep are over pin_bytes",
            Some("pin_bytes"),
        );
    }
    let snapshots: Vec<Value> = req
        .snapshots
        .iter()
        .zip(&held)
        .map(|(id, h)| json!({"id": id, "held": h}))
        .collect();
    let expires_in = if ids.is_empty() && records.is_empty() {
        store.pins.remove(owner);
        Value::Null
    } else {
        let expires = store.now() + req.ttl_s;
        store.pins.insert(
            owner.to_string(),
            Pins {
                snapshots: ids,
                contexts: records,
                expires,
            },
        );
        json!(req.ttl_s)
    };
    store.save();
    let mut out = json!({"owner": owner, "snapshots": snapshots, "expires_in_s": expires_in});
    if !contexts.is_empty() {
        out["contexts"] = json!(contexts);
    }
    Resp::Json(200, out)
}

// ---- reads

fn letter_tokens(letters: &[String]) -> Result<Vec<u32>, Resp> {
    read::letter_tokens(letters).map_err(|e| bad_param("letters", e))
}

fn reads(store: &mut Store, body: &[u8]) -> Resp {
    let req: ReadsRequest = match parse(body, "reads") {
        Ok(r) => r,
        Err(r) => return r,
    };
    let m = match route(store, &req.model) {
        Ok(m) => m,
        Err(r) => return r,
    };
    if let Err(e) = req.validate() {
        return invalid(e);
    }
    if let Err(r) = check_thinking(store, &m, &req.contexts.iter().collect::<Vec<_>>(), true) {
        return r;
    }
    if let Err(r) = check_objects(store, &m, &objects_in(&req.contexts)) {
        return r;
    }
    let steers = match steer_of(store, &m, &req.contexts.iter().collect::<Vec<_>>(), true) {
        Ok(s) => s,
        Err(r) => return r,
    };
    let letters = match letter_tokens(&req.letters) {
        Ok(l) => l,
        Err(r) => return r,
    };
    let suffixes: Vec<Vec<u32>> = req.suffixes.iter().map(|s| model::tokenize_suffix(s)).collect();
    let longest = suffixes.iter().map(Vec::len).max().unwrap_or(0);
    let top = req.top.unwrap_or(8).min(64);
    let control: Vec<Value> = req
        .suffixes
        .iter()
        .enumerate()
        .flat_map(|(i, s)| {
            model::control_hits(s)
                .into_iter()
                .map(move |t| json!({"where": format!("suffix:{}", i), "token": t}))
        })
        .collect();
    let mut out = Vec::new();
    let mut usage = Usage::default();
    for (ci, c) in req.contexts.iter().enumerate() {
        let n = model::render(&c.tools, c.thinking, &c.messages, false).end;
        if n + longest > store.cfg.context_tokens {
            return too_long("context and its longest suffix", n + longest, store.cfg.context_tokens);
        }
        let b = build(store, &m, c, false);
        let base = State::after(m.seed, &b.tokens);
        for (si, suffix) in suffixes.iter().enumerate() {
            // The first suffix feeds the context past what was held; each read feeds its suffix.
            let kept = if si == 0 { b.kept } else { n };
            usage.prompt += (n + suffix.len()) as u64;
            usage.kept += kept as u64;
            usage.fed += (n + suffix.len() - kept) as u64;
            let st = suffix.iter().fold(base, |s, &t| s.step(t));
            let lp = model::log_softmax(&logits_of(st, &steers[ci]));
            let mut logprobs = Map::new();
            let mut ls = Vec::new();
            for (l, &id) in req.letters.iter().zip(&letters) {
                logprobs.insert(l.clone(), json!(lp[id as usize]));
                ls.push(lp[id as usize]);
            }
            let mut order: Vec<usize> = (0..VOCAB).collect();
            order.sort_by(|a, b| lp[*b].total_cmp(&lp[*a]).then(a.cmp(b)));
            let tops: Vec<Value> = order
                .iter()
                .take(top)
                .map(|&i| json!({"token": model::piece(i as u32), "id": i, "logprob": lp[i]}))
                .collect();
            out.push(json!({"context": ci, "snapshot": b.head, "suffix": si, "logprobs": logprobs, "mass": math::log_sum_exp(&ls), "top": tops}));
        }
    }
    usage.media = media_usage(
        store,
        &[
            objects_in(&req.contexts),
            vectors_in(&req.contexts.iter().collect::<Vec<_>>()),
        ]
        .concat(),
        &[],
    );
    Resp::Json(
        200,
        json!({"model": m.name, "reads": out, "signals": {"control_text": control}, "usage": usage}),
    )
}

// ---- generations

struct Rng(u64);

impl Rng {
    fn unit(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }
}

#[derive(PartialEq, Clone, Copy)]
enum Phase {
    Think,
    Answer,
}

/// Picks a token among `cands` by their logits: the largest at temperature 0, else a draw.
/// Returns the token, its probability among the candidates, and their entropy.
fn pick(
    cands: &[u32],
    logits: &[f64; VOCAB],
    temperature: f64,
    top_k: usize,
    top_p: f64,
    min_p: f64,
    rng: &mut Rng,
) -> (u32, f64, f64) {
    let max = cands
        .iter()
        .map(|&c| logits[c as usize])
        .fold(f64::NEG_INFINITY, f64::max);
    let w: Vec<f64> = cands.iter().map(|&c| (logits[c as usize] - max).exp()).collect();
    let z: f64 = w.iter().sum();
    let p: Vec<f64> = w.iter().map(|x| x / z).collect();
    let h: f64 = -p.iter().map(|x| x * x.ln()).sum::<f64>();
    let mut order: Vec<usize> = (0..cands.len()).collect();
    order.sort_by(|a, b| p[*b].total_cmp(&p[*a]).then(cands[*a].cmp(&cands[*b])));
    if temperature == 0.0 {
        return (cands[order[0]], p[order[0]], h);
    }
    let mut kept: Vec<usize> = Vec::new();
    let mut acc = 0.0;
    for &i in &order {
        if (top_k > 0 && kept.len() >= top_k) || (!kept.is_empty() && (acc >= top_p || p[i] < min_p * p[order[0]])) {
            break;
        }
        kept.push(i);
        acc += p[i];
    }
    let t: Vec<f64> = kept
        .iter()
        .map(|&i| (logits[cands[i] as usize] - max) / temperature)
        .collect();
    let tm = t.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let tw: Vec<f64> = t.iter().map(|x| (x - tm).exp()).collect();
    let mut r = rng.unit() * tw.iter().sum::<f64>();
    for (k, &i) in kept.iter().enumerate() {
        r -= tw[k];
        if r <= 0.0 {
            return (cands[i], p[i], h);
        }
    }
    let i = *kept.last().unwrap();
    (cands[i], p[i], h)
}

fn generations(store: &mut Store, body: &[u8]) -> Resp {
    let req: GenerationRequest = match parse(body, "generation") {
        Ok(r) => r,
        Err(r) => return r,
    };
    let m = match route(store, &req.model) {
        Ok(m) => m,
        Err(r) => return r,
    };
    if let Err(e) = req.validate() {
        return invalid(e);
    }
    if let Err(r) = check_thinking(store, &m, &[&req.context], false) {
        return r;
    }
    if let Err(r) = check_objects(store, &m, &objects_of(&req.context.messages)) {
        return r;
    }
    let steer = match steer_of(store, &m, &[&req.context], false) {
        Ok(mut s) => s.remove(0),
        Err(r) => return r,
    };
    if !req.decisions.is_empty() {
        return bad_param(
            "decisions",
            "nothing ran: riding decisions need the ride capability, which this model does not have; send the generation without decisions",
        );
    }
    let output = match &req.output {
        None => None,
        Some(o) => {
            let id: ServerIdentity = serde_json::from_value(identity(store)).expect("the fake's identity decodes");
            let served = id
                .models
                .iter()
                .find(|s| s.model == m.name)
                .expect("identity lists the config's models");
            if let Err(e) = o.check(served) {
                return invalid(e);
            }
            if let Some(k) = o.options.keys().find(|k| k.as_str() != "bytes") {
                return bad_param(
                    &format!("output.options.{}", k),
                    format!(
                        "nothing ran: output.options.{} is not an option of {}; it takes bytes, the size of the object",
                        k, m.name
                    ),
                );
            }
            let n = match o.options.get("bytes") {
                None => 4096,
                Some(v) => match v.as_u64().filter(|n| (1..=store.cfg.object_bytes).contains(n)) {
                    Some(n) => n,
                    None => {
                        return bad_param(
                            "output.options.bytes",
                            format!(
                                "nothing ran: output.options.bytes is {}; it is 1 to object_bytes, {}",
                                v, store.cfg.object_bytes
                            ),
                        );
                    }
                },
            };
            Some((o.mime.clone(), n as usize))
        }
    };
    let limit = store.cfg.context_tokens;
    let max_tokens = req.max_tokens as usize;
    if max_tokens > limit {
        return bad_param("max_tokens", format!("max_tokens is 1 to {}", limit));
    }
    let c = &req.context;
    let thinking = c.thinking;
    if let Err(e) = model::check_open(&c.tools, thinking, &c.messages) {
        return invalid(e);
    }
    // An open message takes the place of the generation prompt, and the reply starts in the
    // phase it sets.
    let open = c.open();
    let starts_thinking = model::starts_in_reasoning(thinking, &c.messages);
    let prompt = model::render(&c.tools, thinking, &c.messages, true);
    if prompt.tokens.len() >= limit {
        return context_full(prompt.tokens.len(), limit);
    }
    let stream = req.stream.unwrap_or(false);
    // The text of the last message, with the text parts of a message of parts joined.
    let last: String = c
        .messages
        .last()
        .and_then(|m| m.content.as_ref())
        .map(|content| {
            content
                .parts()
                .into_iter()
                .filter_map(|p| match p {
                    nagaya_api::Part::Text { text } => Some(text),
                    nagaya_api::Part::Object { .. } | nagaya_api::Part::Cartridge { .. } => None,
                })
                .collect()
        })
        .unwrap_or_default();
    let fail = last.contains("FAIL");
    if fail && !stream {
        return err(
            500,
            "internal",
            "nothing was returned: the fake fails a reply whose context ends with a message containing FAIL",
            None,
        );
    }
    let b = build(store, &m, c, false);
    let sample = req.sample.clone().unwrap_or_default();
    let temperature = sample.temperature.unwrap_or(1.0);
    let seed = sample.seed.unwrap_or_else(|| {
        u64::from_le_bytes(
            blake3::hash(&prompt.tokens.iter().flat_map(|t| t.to_le_bytes()).collect::<Vec<u8>>()).as_bytes()[..8]
                .try_into()
                .unwrap(),
        )
    });
    let mut rng = Rng(seed);
    let trigger = !c.tools.is_empty() && last.contains("CALL");

    let mut toks = prompt.tokens.clone();
    // A build from a sealed snapshot reads its model state rounded, then feeds the rest.
    let mut st = match &b.from {
        Some(id) if store.sealed(id) => toks[b.kept..]
            .iter()
            .fold(State::after(m.seed, &toks[..b.kept]).rounded(), |s, &t| s.step(t)),
        _ => State::after(m.seed, &toks),
    };
    let mut phase = if starts_thinking { Phase::Think } else { Phase::Answer };
    let mut parser = ReplyParser::new(starts_thinking);
    let mut forced: VecDeque<u32> = VecDeque::new();
    let mut queued = false;
    let mut events = vec![StreamEvent::Ping];
    let mut ended = false;
    let mut n = 0;
    let mut thought = 0;
    let letters: Vec<u32> = (b'a'..=b'z').map(u32::from).chain([u32::from(b' ')]).collect();
    while n < max_tokens && toks.len() < limit {
        if phase == Phase::Answer && trigger && !queued {
            queued = true;
            let name = c.tool_names().first().copied().unwrap_or("tool").to_string();
            forced.push_back(model::CALL);
            forced.extend(format!("{}({{}})", name).bytes().map(u32::from));
            forced.extend([model::ENDCALL, model::END]);
        }
        let (tok, p, h) = if let Some(f) = forced.pop_front() {
            (f, 1.0, 0.0)
        } else {
            let mut cands = letters.clone();
            cands.push(if phase == Phase::Think {
                model::ENDTHINK
            } else {
                model::END
            });
            pick(
                &cands,
                &logits_of(st, &steer),
                temperature,
                sample.top_k.unwrap_or(0) as usize,
                sample.top_p.unwrap_or(1.0),
                sample.min_p.unwrap_or(0.0),
                &mut rng,
            )
        };
        n += 1;
        toks.push(tok);
        st = st.step(tok);
        let Step { phase: kind, piece } = parser.push(tok);
        if kind == EventPhase::Reasoning {
            thought += 1;
        }
        events.push(StreamEvent::Token(TokenEvent {
            id: tok,
            piece,
            phase: kind,
            p,
            h,
            n: n as u64,
            tps: None,
        }));
        if fail && n == 2 {
            let e = ErrorBody::new(
                ErrorType::Internal,
                "the reply stopped: the fake fails a reply whose context ends with a message containing FAIL",
            );
            events.push(StreamEvent::Error(e));
            return Resp::Sse(events);
        }
        match (phase, tok) {
            (Phase::Think, model::ENDTHINK) => phase = Phase::Answer,
            (_, model::END) => {
                ended = true;
                break;
            }
            _ => {}
        }
    }
    let next = parser.phase();
    let Reply {
        reasoning,
        content,
        calls: written,
        ..
    } = parser.finish();
    // The reply's turn ending comes first, then a full context, then max_tokens.
    let finish = match (ended, written.is_empty()) {
        (true, true) => "end_turn",
        (true, false) => "tool_use",
        _ if toks.len() >= limit => "context_full",
        _ => "max_tokens",
    };
    // `done` is the whole message: the open text as sent, then the sampled text.
    let reasoning = format!(
        "{}{}",
        open.and_then(|m| m.reasoning.as_deref()).unwrap_or(""),
        reasoning
    );
    let content = format!("{}{}", open.and_then(|m| m.text()).unwrap_or(""), content);
    // The calls as the parser read them: a call that does not parse is kept as written.
    let call_id = |k: usize| format!("call_{}_{}", prompt.tokens.len(), k);
    let tool_calls: Vec<ToolCall> = written
        .iter()
        .enumerate()
        .filter_map(|(k, w)| match w {
            Call::Parsed { name, input } => Some(ToolCall {
                id: call_id(k),
                name: name.clone(),
                input: input.clone(),
            }),
            Call::Malformed { .. } => None,
        })
        .collect();
    let wire_calls: Vec<Value> = written
        .iter()
        .enumerate()
        .map(|(k, w)| match w {
            Call::Parsed { name, input } => json!({"id": call_id(k), "name": name, "input": input}),
            Call::Malformed { text, error } => {
                let name = text.split_once('(').map(|(n, _)| n).filter(|n| !n.is_empty());
                json!({"id": call_id(k), "name": name, "raw": text, "error": error})
            }
        })
        .collect();
    let unparsed = tool_calls.len() != written.len();
    // An output is written whatever the reply's finish. Its object follows the reply's text in the
    // reply's message, so the held head is the context that a client sends back.
    let mut outputs = Vec::new();
    if let Some((mime, size)) = &output {
        let bytes = output_bytes(&m, seed, mime, &prompt.tokens, *size);
        let id = nagaya_api::content_id(&bytes);
        store
            .objects
            .entry(id.clone())
            .or_insert_with(|| (mime.clone(), bytes.clone()));
        if stream {
            let pending = format!(
                "pending:{}",
                blake3::hash(format!("{}-{}", id, store.pending.len()).as_bytes()).to_hex()
            );
            store.pending.insert(pending.clone(), id.clone());
            events.insert(
                0,
                StreamEvent::Output(OutputEvent {
                    index: 0,
                    mime: mime.clone(),
                    pending,
                }),
            );
            // The fake makes an output in 2 steps. A preview is the first 16 bytes of the output.
            let mut steps = Vec::new();
            for step in 1..=2 {
                steps.push(StreamEvent::Progress(ProgressEvent {
                    index: Some(0),
                    step,
                    of: 2,
                }));
                if req.previews == Some(true) {
                    let preview = bytes[..bytes.len().min(16)].to_vec();
                    let id = nagaya_api::content_id(&preview);
                    store
                        .objects
                        .entry(id.clone())
                        .or_insert_with(|| (mime.clone(), preview));
                    let id = nagaya_api::ids::ContentId::parse(id).expect("a content id parses");
                    steps.push(StreamEvent::Preview(PreviewEvent {
                        index: Some(0),
                        step,
                        of: 2,
                        id: Some(id),
                        mime: Some(mime.clone()),
                        text: None,
                    }));
                }
            }
            events.splice(0..0, steps);
        }
        outputs.push(json!({"index": 0, "id": id, "mime": mime, "bytes": bytes.len()}));
    }
    let reply = Message {
        reasoning: Some(reasoning.clone()).filter(|r| !r.is_empty()),
        tool_calls: tool_calls.clone(),
        ..Message::assistant(content.clone())
    };
    let text = Some(content.clone()).filter(|c| !c.is_empty());
    let reply_content = if outputs.is_empty() {
        text.map(Into::into)
    } else {
        let mut parts: Vec<nagaya_api::Part> = text.map(|text| nagaya_api::Part::Text { text }).into_iter().collect();
        parts.extend(outputs.iter().map(|o| nagaya_api::Part::Object {
            id: o["id"].as_str().unwrap_or("").to_string(),
            mime: o["mime"].as_str().unwrap_or("").to_string(),
        }));
        Some(nagaya_api::Content::Parts(parts))
    };
    let reply = Message {
        content: reply_content,
        ..reply
    };
    let mut messages: Vec<Message> = c.messages.clone();
    if open.is_some() {
        messages.pop();
    }
    // A reply cut by max_tokens holds the head of its open rendering, which is the prompt and the
    // sampled tokens; one cut inside a call has none, because an open message holds no calls.
    let (head, snapshots) = if finish == "max_tokens" {
        let cut = Message {
            content: (next == EventPhase::Content).then(|| content.clone().into()),
            tool_calls: Vec::new(),
            ..reply.clone().opened()
        };
        messages.push(cut);
        let after = Context { messages, ..c.clone() };
        if next != EventPhase::Call && written.is_empty() && after.check().is_ok() {
            let held = build(store, &m, &after, false);
            if store.cfg.seal_cut_heads {
                store.seal(&held.head);
            }
            (json!(held.head), held.infos(store))
        } else {
            (Value::Null, b.infos(store))
        }
    } else if unparsed {
        // A call that does not parse goes back as text, so the server cannot know its rendering.
        (Value::Null, b.infos(store))
    } else if store.cfg.lose_plain_heads && !c.messages.last().is_some_and(|m| m.snap) {
        // The fault of a server that loses the boundary at the end of an unmarked message.
        (Value::Null, b.infos(store))
    } else {
        messages.push(reply);
        let held = build(store, &m, &Context { messages, ..c.clone() }, false);
        (json!(held.head), held.infos(store))
    };
    let written: Vec<u64> = outputs.iter().map(|o| o["bytes"].as_u64().unwrap_or(0)).collect();
    let usage = Usage {
        prompt: prompt.tokens.len() as u64,
        kept: b.kept as u64,
        fed: (prompt.tokens.len() - b.kept) as u64,
        completion: n as u64,
        reasoning: thought,
        media: media_usage(store, &[objects_of(&c.messages), vectors_in(&[c])].concat(), &written),
    };
    let mut done = json!({
        "content": content, "reasoning": reasoning,
        "tool_calls": wire_calls,
        "finish": finish,
        "usage": usage,
        "head": head, "snapshots": snapshots, "seed": seed, "ms": {"prefill": 0.0, "decode": 0.0}, "model": m.name,
    });
    if finish == "max_tokens" {
        done["phase"] = json!(next);
    }
    if !outputs.is_empty() {
        done["outputs"] = json!(outputs);
    }
    if stream {
        events.push(StreamEvent::Done(Box::new(
            serde_json::from_value(done).expect("the fake's done decodes"),
        )));
        Resp::Sse(events)
    } else {
        Resp::Json(200, done)
    }
}

// ---- decisions

struct Asked<'a> {
    questions: &'a [Question],
    asked: Vec<usize>,
    /// Question index to the chosen option positions.
    chosen: Vec<Vec<usize>>,
}

/// One read of a decision: the head it read after, each asked question's option log
/// probabilities, its index, and its `rendered_hash`.
type ReadOut = (Option<String>, Vec<Vec<f64>>, usize, String);

fn decisions(store: &mut Store, body: &[u8]) -> Resp {
    let t0 = std::time::Instant::now();
    let req: DecisionRequest = match parse(body, "decision") {
        Ok(r) => r,
        Err(r) => return r,
    };
    let m = match route(store, &req.model) {
        Ok(m) => m,
        Err(r) => return r,
    };
    if let Some(t) = &req.think
        && t.tokens > 0
    {
        return bad_param(
            "think",
            "think above 0 tokens needs the think capability, which this model does not have",
        );
    }
    if let Err(e) = req.validate() {
        return invalid(e);
    }
    let mut objects = objects_in(&req.contexts);
    objects.extend(req.case_media.iter().enumerate().map(|(i, o)| Named {
        at: format!("case_media[{}]", i),
        object: o.clone(),
        assistant: false,
    }));
    if let Err(r) = check_thinking(store, &m, &req.contexts.iter().collect::<Vec<_>>(), true) {
        return r;
    }
    if let Err(r) = check_objects(store, &m, &objects) {
        return r;
    }
    let steers = match steer_of(store, &m, &req.contexts.iter().collect::<Vec<_>>(), true) {
        Ok(s) => s,
        Err(r) => return r,
    };
    objects.extend(vectors_in(&req.contexts.iter().collect::<Vec<_>>()));
    let spec_id = req.spec_id.clone();
    let Some(v) = store.specs.get(&spec_id) else {
        return not_found(format!("no held spec {}; POST it again", spec_id));
    };
    let (questions, instructions, label) = match parse_spec(v, &rules()) {
        Ok(s) => (s.questions, s.instructions, s.input_label),
        Err(e) => return invalid(e),
    };
    let asked: Vec<usize> = match &req.ask {
        None => (0..questions.len()).collect(),
        Some(ids) => {
            if ids.iter().collect::<HashSet<_>>().len() != ids.len() {
                return bad_param("ask", "ask repeats a question");
            }
            let mut out = Vec::new();
            for id in ids {
                match questions.iter().position(|q| &q.id == id) {
                    Some(i) => out.push(i),
                    None => return bad_param("ask", format!("the spec has no question {}", id)),
                }
            }
            out.sort();
            out
        }
    };
    let mut chosen: Vec<Vec<usize>> = questions.iter().map(|q| (0..q.answer_keys().len()).collect()).collect();
    for (qid, list) in req.options.iter().flatten() {
        let Some(qi) = questions.iter().position(|q| &q.id == qid) else {
            return bad_param("options", format!("the spec has no question {}", qid));
        };
        let QuestionKind::Choice { options } = &questions[qi].kind else {
            return bad_param("options", format!("{} is not a choice question", qid));
        };
        let names: Option<Vec<&str>> = list.as_array().and_then(|a| a.iter().map(|v| v.as_str()).collect());
        let Some(names) = names else {
            return bad_param("options", "options name a list of option names");
        };
        if names.len() < 2 || names.iter().collect::<HashSet<_>>().len() != names.len() {
            return bad_param("options", "narrow to at least 2 distinct options");
        }
        let mut idx = Vec::new();
        for n in names {
            match options.iter().position(|(o, _)| o == n) {
                Some(i) => idx.push(i),
                None => return bad_param("options", format!("{} has no option {}", qid, n)),
            }
        }
        idx.sort();
        chosen[qi] = idx;
    }
    let case_text = read::case_text(&req.case);
    if case_text.len() > CASE_BYTES {
        return err(
            413,
            "too_large",
            format!(
                "nothing was read: the case is {} bytes; case_bytes is {}",
                case_text.len(),
                CASE_BYTES
            ),
            Some("case_bytes"),
        );
    }
    let pool = req.pool.clone().unwrap_or_default();
    let method = pool.method.unwrap_or(PoolMethod::Linear);
    let weights_kind = pool.weights.unwrap_or(PoolWeights::Uniform);
    let ask = Asked {
        questions: &questions,
        asked,
        chosen,
    };
    let mut control: Vec<Value> = Vec::new();
    for (where_, text) in [("case", case_text.as_str()), ("spec", instructions.as_str())] {
        control.extend(
            model::control_hits(text)
                .into_iter()
                .map(|t| json!({"where": where_, "token": t})),
        );
    }

    // Each read: the context's head, then the answers' log probabilities by asked question.
    let mut reads: Vec<ReadOut> = Vec::new();
    let mut usage = Usage::default();
    let contexts: Vec<Option<&Context>> = if req.contexts.is_empty() {
        vec![None]
    } else {
        req.contexts.iter().map(Some).collect()
    };
    for (ci, c) in contexts.into_iter().enumerate() {
        let plain = Steer::default();
        let steer = if c.is_some() { &steers[ci] } else { &plain };
        // A read keeps what its build kept and feeds the rest of the context, then everything after it.
        let (head, base_tokens, queue, kept) = match c {
            None => (None, read::empty_context(), None, 0),
            Some(c) => {
                let n = model::render(&c.tools, c.thinking, &c.messages, false).end;
                if n > store.cfg.decision_context_tokens {
                    return err(
                        413,
                        "too_large",
                        format!(
                            "context is {} tokens; decisions read contexts of up to {}",
                            n, store.cfg.decision_context_tokens
                        ),
                        Some("decision_context_tokens"),
                    );
                }
                let b = build(store, &m, c, false);
                (
                    Some(b.head),
                    b.tokens,
                    queue_call(c).map(|call| (c, call.id.clone())),
                    b.kept,
                )
            }
        };
        let mut fed = base_tokens.len() - kept;
        let sorted: Vec<usize> = {
            let mut o = ask.asked.clone();
            o.sort_by(|&x, &y| ask.questions[x].id.cmp(&ask.questions[y].id));
            o
        };
        let mut lps: Vec<Option<Vec<f64>>> = vec![None; ask.questions.len()];
        let rendered;
        if let Some((c, call_id)) = queue {
            let asked_ids: Vec<(&str, usize)> = ask
                .asked
                .iter()
                .map(|&qi| (ask.questions[qi].id.as_str(), ask.questions[qi].answer_keys().len()))
                .collect();
            if let Err(e) = check_queue_schema(c, &asked_ids) {
                return invalid(e);
            }
            let mut toks = read::queue_start(c, &call_id, &case_text, &req.case_media);
            for &qi in &sorted {
                let q = &ask.questions[qi];
                read::queue_question(&mut toks, &q.id);
                let lp = model::log_softmax(&logits_of(State::after(m.seed, &toks), steer));
                let read: Vec<f64> = ask.chosen[qi]
                    .iter()
                    .map(|&j| lp[read::option_letter(j) as usize])
                    .collect();
                let best = (0..read.len()).fold(0, |b, i| if read[i] > read[b] { i } else { b });
                read::queue_letter(&mut toks, ask.chosen[qi][best]);
                lps[qi] = Some(read);
            }
            rendered = read::rendered_hash(&toks);
            fed += toks.len() - base_tokens.len();
        } else {
            let text_all = read::plain_text(&base_tokens, &instructions, &label, &case_text, &req.case_media);
            for &qi in &ask.asked {
                let q = &ask.questions[qi];
                let toks = read::plain_question(&text_all, &q.id, &q.instructions);
                let lp = model::log_softmax(&logits_of(State::after(m.seed, &toks), steer));
                lps[qi] = Some(
                    ask.chosen[qi]
                        .iter()
                        .map(|&j| lp[read::option_letter(j) as usize])
                        .collect(),
                );
                fed += toks.len() - base_tokens.len();
            }
            rendered = read::rendered_hash(&text_all);
        }
        usage.prompt += (kept + fed) as u64;
        usage.kept += kept as u64;
        usage.fed += fed as u64;
        reads.push((
            head,
            ask.asked.iter().map(|&qi| lps[qi].take().unwrap()).collect(),
            reads.len(),
            rendered,
        ));
    }

    let named: Vec<Option<String>> = (0..reads.len())
        .map(|i| (!req.contexts.is_empty()).then(|| i.to_string()))
        .collect();
    let mut read_answers: Vec<Map<String, Value>> = vec![Map::new(); reads.len()];
    let mut answers = Map::new();
    let mut normalized = Map::new();
    for (ai, &qi) in ask.asked.iter().enumerate() {
        let q = &ask.questions[qi];
        let keys: Vec<String> = ask.chosen[qi].iter().map(|&j| q.answer_keys()[j].clone()).collect();
        let rows: Result<Vec<Row>, _> = reads.iter().map(|r| Row::from_logprobs(&r.1[ai])).collect();
        let rows = match rows {
            Ok(r) => r,
            Err(e) => return bad(e.to_string()),
        };
        let spec = match weights_kind {
            PoolWeights::Uniform => WeightSpec::Uniform,
            PoolWeights::Mass => WeightSpec::Mass,
            PoolWeights::Given => WeightSpec::Given(pool.values.clone().unwrap_or_default()),
        };
        let p = match math::pool(&rows, method, &spec) {
            Ok(p) => p,
            Err(e) => return bad(e.to_string()),
        };
        normalized.insert(q.id.clone(), json!(p.weights));
        let map_of = |v: &[f64]| {
            Value::Object(
                keys.iter()
                    .zip(v)
                    .map(|(k, x)| (k.clone(), json!(x)))
                    .collect::<Map<_, _>>(),
            )
        };
        let legend = |levels: &[String]| {
            Value::Object(
                levels
                    .iter()
                    .enumerate()
                    .map(|(i, l)| (i.to_string(), json!(l)))
                    .collect::<Map<_, _>>(),
            )
        };
        for (ri, row) in rows.iter().enumerate() {
            let lp = &reads[ri].1[ai];
            let top = math::argmax(&row.probs);
            let v = match &q.kind {
                QuestionKind::Choice { .. } => {
                    json!({"type": "choice", "choice": keys[top], "probabilities": map_of(&row.probs), "confidence": math::confidence(row.mass, &row.probs), "logprobs": map_of(lp), "mass": row.mass})
                }
                QuestionKind::Score { levels } => {
                    json!({"type": "score", "score": math::score(&row.probs), "legend": legend(levels), "probabilities": map_of(&row.probs), "confidence": math::confidence(row.mass, &row.probs), "logprobs": map_of(lp), "mass": row.mass})
                }
                _ => json!({"type": "noul", "noul": row.probs[0], "logprobs": map_of(lp), "mass": row.mass}),
            };
            read_answers[ri].insert(q.id.clone(), v);
        }
        let loo = p.leave_one_out.as_ref().map(|l| {
            Value::Object(
                l.iter()
                    .enumerate()
                    .map(|(i, x)| {
                        (
                            named[i].clone().unwrap_or_default(),
                            x.as_ref().map_or(Value::Null, |v| {
                                if matches!(q.kind, QuestionKind::Noul { .. }) {
                                    json!(v[0])
                                } else {
                                    map_of(v)
                                }
                            }),
                        )
                    })
                    .collect::<Map<_, _>>(),
            )
        });
        let mut v = match &q.kind {
            QuestionKind::Choice { .. } => {
                json!({"type": "choice", "choice": keys[math::argmax(&p.probs)], "probabilities": map_of(&p.probs), "confidence": p.confidence(), "agree": p.agree, "spread": p.spread})
            }
            QuestionKind::Score { levels } => {
                json!({"type": "score", "score": math::score(&p.probs), "legend": legend(levels), "probabilities": map_of(&p.probs), "confidence": p.confidence(), "agree": p.agree, "spread": p.spread})
            }
            _ => json!({"type": "noul", "noul": p.probs[0], "agree": p.agree, "spread": p.spread}),
        };
        if let Some(l) = loo {
            v["leave_one_out"] = l;
        }
        answers.insert(q.id.clone(), v);
    }
    let reads_json: Vec<Value> = reads
        .iter()
        .enumerate()
        .map(|(i, (head, _, _, rendered))| json!({"context": if named[i].is_some() { json!(i) } else { Value::Null }, "snapshot": head, "answers": read_answers[i], "rendered_hash": rendered, "tokens": 0, "ms": 0.0}))
        .collect();
    usage.media = media_usage(store, &objects, &[]);
    let mut identity = identity_of(&m);
    identity["spec_id"] = json!(spec_id);
    Resp::Json(
        200,
        json!({"model": m.name, "answers": answers, "reads": reads_json,
               "pool": {"method": method, "weights": weights_kind, "normalized": normalized},
               "signals": {"control_text": control}, "identity": identity,
               "usage": usage,
               "queue_ms": 0.0, "ms": t0.elapsed().as_secs_f64() * 1000.0}),
    )
}

// ---- embeddings

fn embeddings(store: &mut Store, body: &[u8]) -> Resp {
    let req: EmbeddingsRequest = match parse(body, "embeddings") {
        Ok(r) => r,
        Err(r) => return r,
    };
    let id: ServerIdentity = serde_json::from_value(identity(store)).expect("the fake's identity decodes");
    let served = match id.route(&req.model) {
        Ok(m) => m.clone(),
        Err(e) => return invalid(e),
    };
    if served.status != ModelStatus::Ready {
        return Resp::Json(503, serde_json::to_value(ErrorBody::unavailable(&served)).unwrap());
    }
    let d = match req.check(&served) {
        Ok(d) => d,
        Err(e) => return invalid(e),
    };
    let m = store
        .cfg
        .models
        .iter()
        .find(|f| f.name == served.model)
        .cloned()
        .expect("identity lists the config's models");
    if let Err(r) = check_objects(store, &m, &req.objects()) {
        return r;
    }
    let limit = store.cfg.embed_tokens;
    let tokens: Vec<Vec<u32>> = req.inputs.iter().map(|input| embed::tokens(&req.task, input)).collect();
    if !req.dry_run
        && let Some((i, t)) = tokens.iter().enumerate().find(|(_, t)| t.len() > limit)
    {
        let message = format!(
            "nothing was embedded: inputs[{}] is {} tokens with its task prompt; context_tokens is {}; split the input",
            i,
            t.len(),
            limit
        );
        return Resp::Json(
            413,
            json!({"error": {"type": "too_large", "message": message, "param": "context_tokens", "prompt_tokens": t.len(), "context_tokens": limit}}),
        );
    }
    let embeddings: Vec<Embedding> = tokens
        .iter()
        .enumerate()
        .map(|(i, t)| Embedding {
            index: i as u64,
            tokens: t.len() as u64,
            vector: (!req.dry_run).then(|| embed::vector(m.seed, t, d as usize)),
        })
        .collect();
    let all: u64 = embeddings.iter().map(|e| e.tokens).sum();
    let ident = identity_of(&m);
    let identity = DecisionIdentity {
        model: m.name.clone(),
        weight_hash: ident["weight_hash"].as_str().unwrap_or_default().into(),
        tokenizer_hash: ident["tokenizer_hash"].as_str().unwrap_or_default().into(),
        template: ident["template"].as_str().unwrap_or_default().into(),
        engine: ident["engine"].as_str().unwrap_or_default().into(),
        spec_id: None,
    };
    let usage = Usage {
        prompt: all,
        kept: 0,
        fed: if req.dry_run { 0 } else { all },
        completion: 0,
        reasoning: 0,
        media: media_usage(store, &req.objects(), &[]),
    };
    let resp = EmbeddingsResponse {
        model: m.name.clone(),
        task: req.task.clone(),
        dimensions: d,
        embeddings,
        identity,
        usage,
    };
    Resp::Json(200, serde_json::to_value(resp).expect("an embeddings response encodes"))
}

// ---- control vectors

fn control_vectors(store: &mut Store, body: &[u8]) -> Resp {
    let req: ControlVectorRequest = match parse(body, "control-vectors") {
        Ok(r) => r,
        Err(r) => return r,
    };
    let m = match route(store, &req.model) {
        Ok(m) => m,
        Err(r) => return r,
    };
    if let Err(e) = req.validate().and_then(|_| req.check(&served(store, &m))) {
        return invalid(e);
    }
    let contexts = req.contexts();
    let objects: Vec<Named> = contexts
        .iter()
        .flat_map(|(at, c)| {
            objects_of(&c.messages).into_iter().map(move |n| Named {
                at: format!("{}.{}", at, n.at),
                ..n
            })
        })
        .collect();
    if let Err(r) = check_objects(store, &m, &objects) {
        return r;
    }
    let limit = store.cfg.context_tokens;
    let mut usage = Usage::default();
    // The sum of the residuals after each layer at the last prompt token, for each side.
    let mut sums = [
        vec![[0.0f64; WIDTH]; LAYERS as usize],
        vec![[0.0f64; WIDTH]; LAYERS as usize],
    ];
    for (k, (at, c)) in contexts.iter().enumerate() {
        let prompt = model::render(&c.tools, c.thinking, &c.messages, true).tokens;
        if prompt.len() > limit {
            return too_long(&format!("prompt of {}", at), prompt.len(), limit);
        }
        let b = build(store, &m, c, req.dry_run);
        usage.prompt += prompt.len() as u64;
        usage.kept += b.kept as u64;
        usage.fed += (prompt.len() - b.kept) as u64;
        let side = usize::from(k >= req.positive.len());
        for (sum, h) in sums[side]
            .iter_mut()
            .zip(toy_control::residuals(State::after(m.seed, &prompt)))
        {
            for (s, x) in sum.iter_mut().zip(h) {
                *s += x;
            }
        }
    }
    let (np, nn) = (req.positive.len() as f64, req.negative.len() as f64);
    let layers = (0..LAYERS)
        .map(|l| {
            (
                l,
                (0..WIDTH)
                    .map(|j| (sums[0][l as usize][j] / np - sums[1][l as usize][j] / nn) as f32)
                    .collect(),
            )
        })
        .collect();
    let vector = ControlVector {
        model: m.name.clone(),
        weight_hash: weight_hash(&m),
        layers,
    };
    let bytes = vector.to_bytes();
    let id = nagaya_api::content_id(&bytes);
    let written: Vec<u64> = if req.dry_run { vec![] } else { vec![bytes.len() as u64] };
    usage.media = media_usage(store, &objects, &written);
    if !req.dry_run {
        store
            .objects
            .entry(id.clone())
            .or_insert_with(|| (MEDIA_TYPE.to_string(), bytes));
    }
    let ident = identity_of(&m);
    let identity = DecisionIdentity {
        model: m.name.clone(),
        weight_hash: weight_hash(&m),
        tokenizer_hash: ident["tokenizer_hash"].as_str().unwrap_or_default().into(),
        template: ident["template"].as_str().unwrap_or_default().into(),
        engine: ident["engine"].as_str().unwrap_or_default().into(),
        spec_id: None,
    };
    let vector = (!req.dry_run).then(|| nagaya_api::ids::ContentId::parse(id).expect("a content id parses"));
    let contexts = ControlVectorContexts {
        positive: req.positive.len() as u64,
        negative: req.negative.len() as u64,
    };
    let resp = ControlVectorResponse {
        model: m.name.clone(),
        vector,
        layers: LAYERS,
        width: WIDTH as u32,
        contexts,
        identity,
        usage,
    };
    Resp::Json(
        200,
        serde_json::to_value(resp).expect("a control-vector response encodes"),
    )
}
