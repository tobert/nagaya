//! End-to-end tests for shared alias ordered failover (spec 2.3, 11.1a).
//!
//! Spins up 3 in-process HTTP nodes (`host-a`, `host-b`, `host-c`) serving `eg2-a`, `eg2-b`, `eg2-c`
//! that all declare `aliases = ["embeddinggemma2"]`, plus a profile admission check test and a
//! `POST /council/v2/embeddings` failover test through an embedding alias.

#![cfg(feature = "fake")]

use std::collections::BTreeMap;
use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;

use nagaya::admission::{Factory, GroupDevice, OpenError, PlanError, Registry, admit};
use nagaya::cluster::{Cluster, ClusterState};
use nagaya::embedding::{EmbedFamily, EmbeddingConfig, EmbeddingService};
use nagaya::gossip::{ClusterView, NodeView};
use nagaya::http::{Council, Server};
use nagaya::inventory::{Device, Inventory};
use nagaya::process::{Process, Start};
use nagaya::profile::{BudgetSpec, EnginePlacement, PlacementProfile, Residency, StoreSpec, TierSpec};
use nagaya_abi::fake::{FakeAlways, FakeEmbedder};
use nagaya_abi::{Capability, Embedding, Engine, Identity, Limits, PassError, PassOut, Segment, Tap, Tier};
use nagaya_ledger::Ledger;
use serde_json::{Value, json};

#[path = "cluster_support/mod.rs"]
mod cluster_support;
use cluster_support::{Reply, send};

const ALIAS: &str = "embeddinggemma2";

/// Fake embedder wrapper that declares `Capability::Close` so tests can unload it.
struct CloseableEmbedder(FakeEmbedder);

impl CloseableEmbedder {
    fn new() -> Self {
        Self(FakeEmbedder::new(8, 64, 100))
    }

    fn close_limits(mut limits: Limits) -> Limits {
        if !limits.capabilities.contains(&Capability::Close) {
            limits.capabilities.push(Capability::Close);
        }
        limits
    }
}

impl Embedding for CloseableEmbedder {
    fn embedding_max_tokens(&self) -> u32 {
        self.0.embedding_max_tokens()
    }

    fn embedding_dimension(&self) -> u32 {
        self.0.embedding_dimension()
    }

    fn embed(&mut self, ids: &[u32]) -> Result<Vec<f32>, PassError> {
        self.0.embed(ids)
    }
}

impl Engine for CloseableEmbedder {
    fn identity(&self) -> Identity {
        self.0.identity()
    }

    fn limits(&self) -> Limits {
        Self::close_limits(self.0.limits())
    }

    fn pass(&mut self, segments: &[Segment], taps: &[Tap]) -> Result<PassOut, PassError> {
        self.0.pass(segments, taps)
    }

    fn last_error(&self) -> Option<String> {
        self.0.last_error()
    }

    fn embedding(&mut self) -> Option<&mut dyn Embedding> {
        Some(self)
    }
}

/// Minimal fake embedder factory for testing `POST /council/v2/embeddings` through an alias.
struct TestEmbedFactory;

impl Factory for TestEmbedFactory {
    fn served_names(&self, engine: &str, _config: &toml::Table) -> Option<Vec<String>> {
        Some(vec![engine.to_owned()])
    }

    fn plan(&self, _config: &toml::Table, _devices: &[GroupDevice]) -> Result<Limits, PlanError> {
        Ok(CloseableEmbedder::new().limits())
    }

    fn open(&self, _config: &toml::Table, _devices: &[GroupDevice]) -> Result<Box<dyn Engine>, OpenError> {
        Ok(Box::new(CloseableEmbedder::new()))
    }
}

/// Fake toy engine wrapper that declares `Capability::Close` so tests can unload it.
struct CloseableToy(FakeAlways);

impl CloseableToy {
    fn new(model: &str) -> Self {
        let slots = vec![nagaya_abi::SlotLimit {
            bytes: 32768,
            count: 4,
            tokens: 4096,
        }];
        let vocab = nagaya_family_toy::speaking_bias().len();
        Self(
            FakeAlways::with_slots(slots)
                .with_model(model)
                .with_family("toy")
                .with_vocab(vocab)
                .with_logit_bias(nagaya_family_toy::speaking_bias()),
        )
    }
}

impl Engine for CloseableToy {
    fn identity(&self) -> Identity {
        self.0.identity()
    }

    fn limits(&self) -> Limits {
        let mut limits = self.0.limits();
        if !limits.capabilities.contains(&Capability::Close) {
            limits.capabilities.push(Capability::Close);
        }
        limits
    }

    fn pass(&mut self, segments: &[Segment], taps: &[Tap]) -> Result<PassOut, PassError> {
        self.0.pass(segments, taps)
    }

    fn last_error(&self) -> Option<String> {
        self.0.last_error()
    }

    fn parts(&mut self) -> Option<&mut dyn nagaya_abi::Parts> {
        self.0.parts()
    }

    fn coverage(&mut self) -> Option<&mut dyn nagaya_abi::Coverage> {
        self.0.coverage()
    }

    fn seal(&mut self) -> Option<&mut dyn nagaya_abi::Seal> {
        self.0.seal()
    }

    fn slots(&mut self) -> Option<&mut dyn nagaya_abi::Slots> {
        self.0.slots()
    }
}

struct CloseableToyFactory;

impl Factory for CloseableToyFactory {
    fn served_names(&self, _engine: &str, config: &toml::Table) -> Option<Vec<String>> {
        config.get("model")?.as_str().map(|m| vec![m.to_owned()])
    }

    fn plan(&self, config: &toml::Table, _devices: &[GroupDevice]) -> Result<Limits, PlanError> {
        let model = config["model"].as_str().unwrap();
        Ok(CloseableToy::new(model).limits())
    }

    fn open(&self, config: &toml::Table, _devices: &[GroupDevice]) -> Result<Box<dyn Engine>, OpenError> {
        let model = config["model"].as_str().unwrap();
        Ok(Box::new(CloseableToy::new(model)))
    }
}

struct TestEmbedFamily;

impl EmbedFamily for TestEmbedFamily {
    fn tasks(&self) -> Vec<String> {
        vec!["query".to_owned(), "document".to_owned()]
    }

    fn ids(&self, task: &str, text: &str) -> Result<Vec<u32>, String> {
        if task != "query" && task != "document" {
            return Err(format!("unknown task {task}"));
        }
        let mut ids = vec![2];
        ids.extend(text.bytes().map(|b| u32::from(b) + 3));
        ids.push(1);
        Ok(ids)
    }

    fn template(&self) -> String {
        "test-embed:1".to_owned()
    }
}

fn toy_inventory() -> Inventory {
    Inventory {
        devices: vec![Device {
            id: 0,
            name: "device-0".to_owned(),
            pci_address: "0000:00:00.0".to_owned(),
            memory_bytes: 1 << 30,
            unified: false,
            ignored: false,
        }],
        host_bytes: 1 << 30,
    }
}

fn toy_engine(name: &str, model: &str, aliases: &[&str]) -> EnginePlacement {
    EnginePlacement {
        name: name.to_owned(),
        kind: "fake-toy".to_owned(),
        devices: vec![0],
        config: format!("model = \"{model}\"\n").parse().unwrap(),
        family: toml::Table::new(),
        lab: toml::Table::new(),
        aliases: aliases.iter().map(|s| (*s).to_owned()).collect(),
        share: 1,
        residency: Residency::Resident,
        pinned: false,
    }
}

fn embed_engine(name: &str, aliases: &[&str]) -> EnginePlacement {
    EnginePlacement {
        name: name.to_owned(),
        kind: "test-embed".to_owned(),
        devices: vec![0],
        config: toml::Table::new(),
        family: toml::Table::new(),
        lab: toml::Table::new(),
        aliases: aliases.iter().map(|s| (*s).to_owned()).collect(),
        share: 1,
        residency: Residency::Resident,
        pinned: false,
    }
}

fn single_profile(engines: Vec<EnginePlacement>) -> PlacementProfile {
    PlacementProfile {
        engines,
        budgets: vec![BudgetSpec {
            tiers: vec![TierSpec::from(Tier::Device(0)), TierSpec::from(Tier::Host)],
            bytes: 1 << 28,
        }],
        store: Some(StoreSpec {
            nvme: 1 << 28,
            host: Some(1 << 28),
            interval_copies: 0,
            objects: None,
        }),
        cpu: None,
    }
}

struct AliasNode {
    name: String,
    model: String,
    council: Arc<Council>,
    cluster: Arc<Cluster>,
    process: Process,
    http: SocketAddr,
    _directory: tempfile::TempDir,
    _server: Server,
    _runtime: tokio::runtime::Runtime,
}

impl AliasNode {
    fn start_embed(name: &str, model: &str, aliases: &[&str]) -> Self {
        let directory = tempfile::tempdir().unwrap();
        let profile = single_profile(vec![embed_engine(model, aliases)]);
        let mut registry = Registry::new();
        registry.register("test-embed", Box::new(TestEmbedFactory));
        let mut process = Start::new(profile, registry, toy_inventory())
            .store(directory.path())
            .heartbeat(Duration::from_millis(10))
            .timeout(Duration::from_secs(5))
            .start()
            .unwrap();
        process.wait_opens(Duration::from_secs(5)).unwrap();
        let ports = process.ports();
        let mut config =
            EmbeddingConfig::new(model, model).with_aliases(aliases.iter().map(|s| (*s).to_owned()).collect());
        config.dimensions = vec![8, 4, 2];
        let service = EmbeddingService::new(config, Arc::new(TestEmbedFamily), ports.clone()).unwrap();
        let cluster = Arc::new(Cluster::new(name));
        let council = Arc::new(
            Council::new(Vec::new(), None)
                .unwrap()
                .with_embeddings(vec![service])
                .with_loads(ports)
                .with_cluster(Arc::clone(&cluster)),
        );
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .unwrap();
        let server = Server::start(runtime.handle(), "127.0.0.1:0".parse().unwrap(), Arc::clone(&council)).unwrap();
        Self {
            name: name.to_owned(),
            model: model.to_owned(),
            http: server.local_addr(),
            council,
            cluster,
            process,
            _directory: directory,
            _server: server,
            _runtime: runtime,
        }
    }

    fn start_toy(name: &str, model: &str, aliases: &[&str]) -> Self {
        let directory = tempfile::tempdir().unwrap();
        let profile = single_profile(vec![toy_engine(model, model, aliases)]);
        let mut registry = Registry::new();
        registry.register("fake-toy", Box::new(CloseableToyFactory));
        let mut process = Start::new(profile.clone(), registry, toy_inventory())
            .store(directory.path())
            .heartbeat(Duration::from_millis(10))
            .timeout(Duration::from_secs(5))
            .start()
            .unwrap();
        let opened = process.wait_opens(Duration::from_secs(5)).unwrap();
        let ports = process.ports();
        let families = nagaya::serving::FamilyRegistry::compiled_in();
        let council = nagaya::serving::council(&families, &profile, &opened, &ports, directory.path(), &[], None)
            .unwrap()
            .with_loads(ports);
        let cluster = Arc::new(Cluster::new(name));
        let council = Arc::new(council.with_cluster(Arc::clone(&cluster)));
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .unwrap();
        let server = Server::start(runtime.handle(), "127.0.0.1:0".parse().unwrap(), Arc::clone(&council)).unwrap();
        Self {
            name: name.to_owned(),
            model: model.to_owned(),
            http: server.local_addr(),
            council,
            cluster,
            process,
            _directory: directory,
            _server: server,
            _runtime: runtime,
        }
    }

    fn unload(&self) {
        self.process.unload(&self.model).unwrap();
    }

    fn as_peer(&self) -> NodeView {
        let local = self.council.local_identity();
        let mut keys = BTreeMap::new();
        keys.insert(
            "server".to_owned(),
            json!({"http": self.http.to_string(), "limits": local.limits, "capabilities": local.capabilities})
                .to_string(),
        );
        for (engine, models) in self.council.served_by_engine() {
            let state = match models.first().map(|m| m.status) {
                Some(gogi_proto::identity::ModelStatus::Ready) => "ready",
                Some(gogi_proto::identity::ModelStatus::Loading) => "loading",
                Some(gogi_proto::identity::ModelStatus::Draining) => "draining",
                _ => "unloaded",
            };
            let served: Vec<Value> = models
                .into_iter()
                .map(|m| {
                    let mut v = serde_json::to_value(m).unwrap();
                    v.as_object_mut().unwrap().remove("status");
                    v
                })
                .collect();
            keys.insert(
                format!("engine:{engine}"),
                json!({"identity": null, "models": [], "served": served, "state": state, "http": self.http.to_string()})
                    .to_string(),
            );
        }
        NodeView {
            name: self.name.clone(),
            id: format!("{}:1:{}", self.name, self.http),
            generation: 1,
            addr: self.http,
            is_self: false,
            keys,
        }
    }

    fn see(&self, peers: Vec<NodeView>) {
        let mut own = self.as_peer();
        own.is_self = true;
        let mut live = vec![own];
        live.extend(peers);
        let view = ClusterView { live, dead: Vec::new() };
        let local: Vec<_> = self.council.served_by_engine().into_values().flatten().collect();
        self.cluster
            .set(ClusterState::observe(&self.cluster.state(), &view, &self.name, &local));
    }

    fn send(&self, method: &str, path: &str, body: Option<&Value>) -> Reply {
        send(self.http, method, path, body, &[])
    }
}

fn link(nodes: &[&AliasNode]) {
    for node in nodes {
        let peers = nodes
            .iter()
            .filter(|other| other.name != node.name)
            .map(|other| other.as_peer())
            .collect();
        node.see(peers);
        assert!(node.cluster.state().clashes().is_empty(), "{}", node.name);
        assert!(node.cluster.state().lost().is_empty(), "{}", node.name);
    }
}

fn alias_holders(identity: &Value, alias: &str) -> Vec<String> {
    identity["models"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|m| {
            m["aliases"]
                .as_array()
                .is_some_and(|a| a.iter().any(|x| x.as_str() == Some(alias)))
        })
        .map(|m| m["model"].as_str().unwrap().to_owned())
        .collect()
}

fn model_status(identity: &Value, model: &str) -> String {
    identity["models"]
        .as_array()
        .unwrap()
        .iter()
        .find(|m| m["model"] == model)
        .unwrap()["status"]
        .as_str()
        .unwrap()
        .to_owned()
}

fn embed_body(model: &str) -> Value {
    json!({
        "model": model,
        "task": "query",
        "dimensions": 8,
        "inputs": ["hello"],
    })
}

#[test]
fn admission_allows_shared_alias_and_refuses_primary_or_own_alias_clash() {
    let registry = Registry::with_fake();
    let inventory = toy_inventory();

    // Two engines in one profile may share an alias when their primary names are distinct.
    let shared = single_profile(vec![
        toy_engine("e1", "eg2-a", &[ALIAS]),
        toy_engine("e2", "eg2-b", &[ALIAS]),
    ]);
    let mut ledger = Ledger::new();
    admit(&shared, &registry, &inventory, &mut ledger).expect("shared alias should be admitted");

    // Duplicate primary model name is refused.
    let dup_primary = single_profile(vec![toy_engine("e1", "dup", &[]), toy_engine("e2", "dup", &[])]);
    let mut ledger = Ledger::new();
    let error = admit(&dup_primary, &registry, &inventory, &mut ledger)
        .unwrap_err()
        .to_string();
    assert!(error.contains("dup"), "{error}");

    // Alias equal to own primary model name is refused.
    let own_alias = single_profile(vec![toy_engine("e1", "eg2-a", &["eg2-a"])]);
    let mut ledger = Ledger::new();
    let error = admit(&own_alias, &registry, &inventory, &mut ledger)
        .unwrap_err()
        .to_string();
    assert!(error.contains("eg2-a") && error.contains("alias"), "{error}");

    // Alias equal to another engine's primary model name is refused.
    let cross_alias = single_profile(vec![
        toy_engine("e1", "eg2-a", &["eg2-b"]),
        toy_engine("e2", "eg2-b", &[]),
    ]);
    let mut ledger = Ledger::new();
    let error = admit(&cross_alias, &registry, &inventory, &mut ledger)
        .unwrap_err()
        .to_string();
    assert!(error.contains("eg2-b") && error.contains("alias"), "{error}");
}

#[test]
fn three_embedder_nodes_fail_over_in_order_and_return_503_when_all_unloaded() {
    let a = AliasNode::start_embed("host-a", "eg2-a", &[ALIAS]);
    let b = AliasNode::start_embed("host-b", "eg2-b", &[ALIAS]);
    let c = AliasNode::start_embed("host-c", "eg2-c", &[ALIAS]);
    link(&[&a, &b, &c]);

    // Every node sees all 3 primary models, and only eg2-a holds the shared alias.
    for node in [&a, &b, &c] {
        let id = node.send("GET", "/council/v2/identity", None).json();
        assert_eq!(id["models"].as_array().unwrap().len(), 3, "{id}");
        assert_eq!(alias_holders(&id, ALIAS), vec!["eg2-a"], "on {}", node.name);
    }

    // Request to alias on host-c forwards to host-a and returns "model": "eg2-a".
    let reply = c.send("POST", "/council/v2/embeddings", Some(&embed_body(ALIAS)));
    assert_eq!(reply.status, 200, "{}", String::from_utf8_lossy(&reply.body));
    assert_eq!(reply.json()["model"], "eg2-a");

    // Unload eg2-a -> failover to eg2-b.
    a.unload();
    link(&[&a, &b, &c]);
    for node in [&a, &b, &c] {
        let id = node.send("GET", "/council/v2/identity", None).json();
        assert_eq!(alias_holders(&id, ALIAS), vec!["eg2-b"], "on {}", node.name);
    }
    // Even on host-a (which has unloaded eg2-a), request forwards to host-b.
    let reply = a.send("POST", "/council/v2/embeddings", Some(&embed_body(ALIAS)));
    assert_eq!(reply.status, 200, "{}", String::from_utf8_lossy(&reply.body));
    assert_eq!(reply.json()["model"], "eg2-b");

    // Unload eg2-b -> failover to eg2-c.
    b.unload();
    link(&[&a, &b, &c]);
    for node in [&a, &b, &c] {
        let id = node.send("GET", "/council/v2/identity", None).json();
        assert_eq!(alias_holders(&id, ALIAS), vec!["eg2-c"], "on {}", node.name);
    }
    let reply = a.send("POST", "/council/v2/embeddings", Some(&embed_body(ALIAS)));
    assert_eq!(reply.status, 200, "{}", String::from_utf8_lossy(&reply.body));
    assert_eq!(reply.json()["model"], "eg2-c");

    // Unload eg2-c -> all 3 unloaded; tier-1 winner eg2-a keeps alias and requests get 503 model_unavailable.
    c.unload();
    link(&[&a, &b, &c]);
    for node in [&a, &b, &c] {
        let id = node.send("GET", "/council/v2/identity", None).json();
        assert_eq!(alias_holders(&id, ALIAS), vec!["eg2-a"], "on {}", node.name);
        assert_eq!(model_status(&id, "eg2-a"), "unloaded");
        let reply = node.send("POST", "/council/v2/embeddings", Some(&embed_body(ALIAS)));
        assert_eq!(
            reply.status,
            503,
            "on {}: {}",
            node.name,
            String::from_utf8_lossy(&reply.body)
        );
        let body = reply.json();
        assert_eq!(body["error"]["type"], "model_unavailable", "{body}");
        assert_eq!(body["error"]["model"], "eg2-a", "{body}");
    }
}

#[test]
fn node_departure_fails_over_shared_alias_for_text_models() {
    let a = AliasNode::start_toy("host-a", "eg2-a", &[ALIAS]);
    let b = AliasNode::start_toy("host-b", "eg2-b", &[ALIAS]);
    let c = AliasNode::start_toy("host-c", "eg2-c", &[ALIAS]);
    link(&[&a, &b, &c]);

    let gen_body = json!({
        "model": ALIAS,
        "context": {
            "thinking": false,
            "messages": [{"role": "user", "content": "hi"}],
        },
        "max_tokens": 2,
        "sample": {"temperature": 0},
    });
    let reply = c.send("POST", "/council/v2/generations", Some(&gen_body));
    assert_eq!(reply.status, 200, "{}", String::from_utf8_lossy(&reply.body));
    assert_eq!(reply.json()["model"], "eg2-a");

    // host-a leaves the cluster view -> host-b takes over the alias.
    link(&[&b, &c]);
    for node in [&b, &c] {
        let id = node.send("GET", "/council/v2/identity", None).json();
        assert_eq!(alias_holders(&id, ALIAS), vec!["eg2-b"], "on {}", node.name);
    }
    let reply = c.send("POST", "/council/v2/generations", Some(&gen_body));
    assert_eq!(reply.status, 200, "{}", String::from_utf8_lossy(&reply.body));
    assert_eq!(reply.json()["model"], "eg2-b");

    // host-b unloads -> host-c serves locally with model eg2-c.
    b.unload();
    link(&[&b, &c]);
    let reply = c.send("POST", "/council/v2/generations", Some(&gen_body));
    assert_eq!(reply.status, 200, "{}", String::from_utf8_lossy(&reply.body));
    assert_eq!(reply.json()["model"], "eg2-c");
}

#[test]
fn reprofile_allows_shared_alias_refuses_primary_and_reloads_on_alias_change() {
    use nagaya::reprofile::{Action, Changer, ProfileCall, PutAnswer, change};
    use nagaya::swap::Swap;

    let peer = AliasNode::start_embed("host-a", "eg2-a", &[ALIAS]);
    let dir = tempfile::tempdir().unwrap();
    let initial = single_profile(vec![embed_engine("eg2-b", &[])]);
    let mut registry = Registry::new();
    registry.register("test-embed", Box::new(TestEmbedFactory));
    let mut process = Start::new(initial.clone(), registry, toy_inventory())
        .store(dir.path())
        .heartbeat(Duration::from_millis(10))
        .timeout(Duration::from_secs(5))
        .start()
        .unwrap();
    process.wait_opens(Duration::from_secs(5)).unwrap();

    // Changing only `aliases` is a Reload requiring restart.
    let with_alias = single_profile(vec![embed_engine("eg2-b", &[ALIAS])]);
    let diff = change(&initial, &with_alias, |_| true);
    assert!(diff.restart, "{diff:?}");
    assert_eq!(diff.actions[0].action, Action::Reload);

    let cluster = Arc::new(Cluster::new("host-b"));
    let peer_view = peer.as_peer();
    let own = NodeView {
        name: "host-b".to_owned(),
        id: "host-b:1:127.0.0.1:2".to_owned(),
        generation: 1,
        addr: "127.0.0.1:2".parse().unwrap(),
        is_self: true,
        keys: BTreeMap::new(),
    };
    let view = ClusterView {
        live: vec![own, peer_view],
        dead: Vec::new(),
    };
    cluster.set(ClusterState::observe(&ClusterState::default(), &view, "host-b", &[]));

    let (changer, calls) = Changer::new();
    let mut changer = changer.with_cluster(cluster);
    let mut swap = Swap::open(dir.path(), "host-b", initial.clone()).unwrap();

    let put = |changer: &mut Changer, swap: &mut Swap, profile: PlacementProfile| -> PutAnswer {
        let (tx, rx) = std::sync::mpsc::channel();
        calls.send(ProfileCall::Put(profile, tx)).unwrap();
        let _ = changer.tick(swap, &process).unwrap();
        rx.recv().unwrap()
    };

    // Adding alias that equals peer's primary name is refused.
    let alias_hits_primary = single_profile(vec![embed_engine("eg2-b", &["eg2-a"])]);
    assert!(
        matches!(put(&mut changer, &mut swap, alias_hits_primary), PutAnswer::Invalid(ref msg) if msg.contains("eg2-a") && msg.contains("alias"))
    );

    // Adding primary name that equals peer's raw alias is refused.
    let primary_hits_alias = single_profile(vec![embed_engine(ALIAS, &[])]);
    assert!(
        matches!(put(&mut changer, &mut swap, primary_hits_alias), PutAnswer::Invalid(ref msg) if msg.contains(ALIAS))
    );

    // Adding shared alias declared by peer is accepted.
    assert!(matches!(
        put(&mut changer, &mut swap, with_alias),
        PutAnswer::Accepted(ref c) if c.restart
    ));
}
