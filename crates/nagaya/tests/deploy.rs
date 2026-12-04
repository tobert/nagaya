//! The example files in `deploy/`: a Strix Halo machine and a machine with two B70 cards (spec 2.1, 2.4, 10.1). The
//! real loaders read them, so a change to a schema breaks these tests before it breaks an install.
//!
//! The admission of the B70 profile plans from the Gemma 4 checkpoint, and that of the DGX Spark profile from Inkling 2
//! Mini and its drafter. Those tests skip when `GEMMA4_MODEL_DIR`, or `INKLING2_MODEL_DIR` and `DFLASH2_DIR`, are not
//! set, and fail then with `NAGAYA_REQUIRE_MODELS=1` (AGENTS "Tests that need a model file").
//!
//! A test must not depend on the layout of one machine. The admission test of the B70 profile reads no engine name and
//! no count.

#[path = "common/qwenimage21.rs"]
mod qwenimage21;

use std::net::SocketAddr;
use std::path::{Path, PathBuf};

use nagaya::admission::{Factory, GroupDevice, OpenError, PlanError, Registry, admit};
use nagaya::bootstrap::Bootstrap;
use nagaya::inventory::Probe;
use nagaya::probe::FileProbe;
use nagaya::profile::{PROFILE_FILE, PlacementProfile, Residency, TierSpec};
use nagaya_abi::{Engine, Limits, Tier};
use nagaya_ledger::Ledger;

/// The host safety floor of spec 4.7: 12 GiB of MemAvailable stay free.
const FLOOR: u64 = 12 << 30;

/// The repository root, two levels above the crate.
fn repo() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn deploy(name: &str) -> PathBuf {
    repo().join("deploy").join(name)
}

/// The folder of the Strix Halo example: one gfx1151 GPU with unified memory.
const STRIX: &str = "strix-halo";

/// The folder of the B70 example: two Intel Arc Pro B70 cards and an iGPU that drives the display.
const B70: &str = "b70-pair";

/// The folder of the DGX Spark example: one NVIDIA GB10 GPU with unified memory.
const SPARK: &str = "dgx-spark";

/// The path of the bootstrap config that each unit names. The install copies the example there (docs/deploy.md).
const CONFIG: &str = "NAGAYA_CONFIG=%h/.config/nagaya/nagaya.toml";

fn bootstrap() -> Bootstrap {
    Bootstrap::read(&deploy(STRIX).join("nagaya.toml")).unwrap()
}

fn profile() -> PlacementProfile {
    PlacementProfile::read(&deploy(STRIX).join(PROFILE_FILE)).unwrap()
}

fn b70_bootstrap() -> Bootstrap {
    Bootstrap::read(&deploy(B70).join("nagaya.toml")).unwrap()
}

fn b70_profile() -> PlacementProfile {
    PlacementProfile::read(&deploy(B70).join(PROFILE_FILE)).unwrap()
}

/// The value of a `Key=value` line in the unit. Panics when the key is missing or appears twice.
fn unit_value(unit: &str, key: &str) -> String {
    let prefix = format!("{key}=");
    let values: Vec<&str> = unit.lines().filter_map(|line| line.strip_prefix(&prefix)).collect();
    assert_eq!(
        values.len(),
        1,
        "the unit needs one `{key}=` line; it has {}",
        values.len()
    );
    values[0].to_owned()
}

fn unit() -> String {
    std::fs::read_to_string(deploy(STRIX).join("nagaya.service")).unwrap()
}

fn b70_unit() -> String {
    std::fs::read_to_string(deploy(B70).join("nagaya.service")).unwrap()
}

/// The values of the `Environment=` lines of a unit.
fn environment(unit: &str) -> Vec<&str> {
    unit.lines()
        .filter_map(|line| line.strip_prefix("Environment="))
        .collect()
}

/// An example address of RFC 5737 (192.0.2.0/24), so that no example names a real network.
fn is_documentation_address(address: SocketAddr) -> bool {
    matches!(address.ip(), std::net::IpAddr::V4(ip) if ip.octets()[..3] == [192, 0, 2])
}

#[test]
fn the_strix_halo_config_binds_an_example_address_and_an_absolute_store() {
    let config = bootstrap();
    assert!(is_documentation_address(config.http_bind), "{}", config.http_bind);
    assert_eq!(config.http_bind.port(), 8090);
    assert_eq!(config.gossip_bind.ip(), config.http_bind.ip());
    assert_ne!(config.gossip_bind.port(), config.http_bind.port());
    assert!(config.store_dir.is_absolute(), "the loader does not expand `~`");
}

#[test]
fn the_two_examples_seed_each_other_for_one_cluster() {
    // Each machine seeds the gossip address of the other, so they join one cluster (spec 2.1, 2.3).
    let strix = bootstrap();
    let b70 = b70_bootstrap();
    assert_eq!(strix.seed_peers, vec![b70.gossip_bind]);
    assert_eq!(b70.seed_peers, vec![strix.gossip_bind]);
}

#[test]
fn the_profile_names_the_qwen38_engine_and_the_store_budgets() {
    let profile = profile();
    assert_eq!(profile.engines.len(), 3, "the Qwen3.8 engine, Qwen-Image, and Qwen4");
    let engine = &profile.engines[0];
    assert_eq!(engine.name, "qwen38");
    assert_eq!(engine.kind, "mk-qwen38-gfx1151");
    // Qwen-Image stays loaded, and the Qwen3.8 engine swaps in through the load route (spec 3.3b).
    assert_eq!(engine.residency, Residency::OnDemand);
    assert_eq!(engine.devices, vec![0]);
    // The factory of the Qwen3.8 engine plans from this key (`nagaya::qwen38`). It refuses any other key.
    let keys: Vec<&String> = engine.config.keys().collect();
    assert_eq!(keys, vec!["weights_bytes"]);
    assert!(engine.config["weights_bytes"].as_integer().unwrap() > 0);
    let store = profile.store.expect("an engine needs a [store] table (spec 4.1a)");
    assert!(store.nvme > 0);
    assert!(
        store.host.is_some(),
        "the host budget of the store is explicit in the pool of unified memory"
    );
    // Objects have their own budget of 200 GiB (spec 6.15).
    assert_eq!(store.objects, Some(200 << 30));
}

#[test]
fn the_profile_names_qwen_image_with_its_files_and_a_plan_table() {
    let profile = profile();
    let engine = &profile.engines[1];
    assert_eq!(engine.name, "qwen-image-fusal");
    assert_eq!(engine.kind, nagaya::qwenimage21::KIND);
    assert_eq!(engine.residency, Residency::Resident);
    assert_eq!(engine.devices, vec![0]);
    let config = nagaya::qwenimage21::config(&engine.config).unwrap();
    assert!(config.lora.is_some(), "the variant is FUSAL");
    assert!(
        config.plan_dir.is_some(),
        "the plan table is a file in the store directory (spec 12.1)"
    );
}

#[test]
fn the_profile_names_qwen4_with_long_context_slots_that_fit_the_pool() {
    let profile = profile();
    let engine = &profile.engines[2];
    assert_eq!(engine.name, "qwen4");
    assert_eq!(engine.kind, nagaya::qwen4::KIND);
    assert_eq!(engine.residency, Residency::OnDemand);
    assert!(
        engine.family.is_empty(),
        "an on-demand text engine keeps its family table empty (admission::check_residency)"
    );
    assert_eq!(engine.devices, vec![0]);
    let cfg = nagaya::qwen4::Qwen4Config::parse(&engine.config).expect("valid qwen4 config");
    let limits = nagaya_mk_qwen4_gfx1151::plan(cfg.weights_bytes, &cfg.slots).expect("valid qwen4 limits");
    let mandatory: u64 = limits.memory.mandatory.iter().map(|t| t.bytes).sum();
    let pool = [TierSpec::from(Tier::Device(0)), TierSpec::from(Tier::Host)];
    let budget = profile.budgets.iter().find(|b| b.tiers == pool).unwrap();
    let store = profile.store.unwrap().host.unwrap();
    // Qwen-Image declared total from docs/deploy.md (29,873,193,256 weights + 7 GiB scratch).
    let qwen_image_bytes: u64 = 29_873_193_256 + (7u64 << 30);
    let combined = mandatory + qwen_image_bytes + store;
    assert!(
        combined + (12u64 << 30) <= budget.bytes,
        "qwen4 ({mandatory}) + qwen-image ({qwen_image_bytes}) + store ({store}) = {combined} must fit 112 GiB pool ({}) with >= 12 GiB free",
        budget.bytes
    );
}

/// The plans of both engines and the store's host budget fit the pool, with room for a staging copy of a context of
/// 32,768 tokens (docs/deploy.md, "Two engines on one GPU"). The plan of Qwen-Image reads the headers of its files, so
/// the test takes the model folders from config, and it skips when they are absent.
#[test]
fn both_engines_and_the_store_fit_the_pool_with_room_for_a_staging_copy() {
    let Some((model, fusal)) =
        qwenimage21::folders("both_engines_and_the_store_fit_the_pool_with_room_for_a_staging_copy")
    else {
        return;
    };
    let store_dir = tempfile::tempdir().unwrap();
    let mut profile = profile();
    qwenimage21::localize(&mut profile.engines[1].config, &model, &fusal, store_dir.path());
    let config = nagaya::qwenimage21::config(&profile.engines[1].config).unwrap();
    let qwen38_weights = profile.engines[0].config["weights_bytes"].as_integer().unwrap() as u64;
    let qwen38_terms: u64 = nagaya_mk_qwen38_gfx1151_plan(qwen38_weights);
    let qwen: u64 = nagaya_mk_qwenimage21_gfx1151::plan::plan(&config)
        .unwrap()
        .memory
        .mandatory
        .iter()
        .map(|term| term.bytes)
        .sum();
    let pool = [TierSpec::from(Tier::Device(0)), TierSpec::from(Tier::Host)];
    let budget = profile.budgets.iter().find(|budget| budget.tiers == pool).unwrap();
    let store = profile.store.unwrap().host.unwrap();
    let room = budget.bytes as i128 - (qwen38_terms + qwen + store) as i128;
    eprintln!("qwen38 {qwen38_terms}, qwen-image {qwen}, store {store}: {room} bytes stay free in the pool");
    // A staging copy of a context of 32,768 tokens is about 1.93 GB (docs/deploy.md, "The memory budgets").
    assert!(
        room >= 1_930_000_000,
        "the pool keeps {room} bytes free; a staging copy needs about 1.93 GB"
    );
}

/// The mandatory terms of the Qwen3.8 engine for its weights: the weights, the pass scratch and the context pool. They
/// are docs/deploy.md's numbers; the engine crate builds only with the feature `hip`.
fn nagaya_mk_qwen38_gfx1151_plan(weights: u64) -> u64 {
    assert_eq!(
        weights, 65_490_227_200,
        "a new weights size changes the sum of docs/deploy.md"
    );
    78_012_452_864
}

#[test]
fn the_pooled_budget_leaves_the_host_safety_floor_free() {
    // Spec 4.1: device(0) and host are one pool of unified memory. Spec 4.7: 12 GiB of MemAvailable stay free.
    let profile = profile();
    let inventory = FileProbe::new(repo().join("crates/nagaya/tests/fixtures/probe").join(STRIX))
        .probe()
        .unwrap();
    let pool = [TierSpec::from(Tier::Device(0)), TierSpec::from(Tier::Host)];
    let budget = profile
        .budgets
        .iter()
        .find(|budget| budget.tiers == pool)
        .expect("the Strix Halo example has one budget for device(0) and host");
    assert!(
        budget.bytes + FLOOR <= inventory.host_bytes,
        "the pool is {} bytes; host memory is {} bytes and the floor is {FLOOR} bytes",
        budget.bytes,
        inventory.host_bytes
    );
    let store = profile.store.unwrap();
    assert!(
        store.host.unwrap() < budget.bytes,
        "the store's host budget fits inside the pool"
    );
}

/// Check the restart policy of spec 10.4 and the start limits in a unit.
fn check_restart_policy(unit: &str) {
    assert_eq!(unit_value(unit, "Type"), "notify");
    assert_eq!(unit_value(unit, "Restart"), "on-failure");
    assert_eq!(unit_value(unit, "RestartSec"), "30");
    assert_eq!(unit_value(unit, "RestartPreventExitStatus"), "3");
    assert_eq!(unit_value(unit, "RestartForceExitStatus"), "4");
    assert_eq!(unit_value(unit, "StartLimitIntervalSec"), "600");
    assert_eq!(unit_value(unit, "StartLimitBurst"), "3");
    assert_eq!(unit_value(unit, "TimeoutStartSec"), "300");
    assert_eq!(unit_value(unit, "ExecStart"), "%h/src/nagaya/target/release/nagaya");
}

#[test]
fn the_unit_is_a_notify_unit_with_the_restart_policy_of_spec_10_4() {
    check_restart_policy(&unit());
}

/// A unit reads its config from outside the repository, so a pull never changes a running machine (docs/deploy.md).
#[test]
fn the_unit_reads_the_config_outside_the_repository() {
    let unit = unit();
    let environment = environment(&unit);
    assert!(environment.contains(&CONFIG), "{environment:?}");
    assert!(environment.contains(&"OTEL_EXPORTER_OTLP_ENDPOINT=http://127.0.0.1:4317"));
    assert_eq!(unit_value(&unit, "ExecStart"), "%h/src/nagaya/target/release/nagaya");
}

#[test]
fn the_unit_names_three_shards() {
    let unit = unit();
    let environment: Vec<&str> = unit
        .lines()
        .filter_map(|line| line.strip_prefix("Environment="))
        .collect();
    let shards = environment
        .iter()
        .find_map(|value| {
            value
                .strip_prefix("\"QWEN38_SHARDS=")
                .and_then(|rest| rest.strip_suffix('"'))
        })
        .expect("the unit sets QWEN38_SHARDS in quotes");
    let paths: Vec<&str> = shards.split(':').collect();
    assert_eq!(paths.len(), 3, "the unit sets three shards, with : between them");
    for (index, path) in paths.iter().enumerate() {
        assert!(path.ends_with(&format!("-0000{}-of-00003.gguf", index + 1)), "{path}");
    }
}

#[test]
fn the_b70_config_binds_an_example_address_and_ignores_the_igpu() {
    let config = b70_bootstrap();
    assert!(is_documentation_address(config.http_bind), "{}", config.http_bind);
    assert_eq!(config.http_bind.port(), 8091);
    assert_eq!(config.gossip_bind.ip(), config.http_bind.ip());
    assert_ne!(config.gossip_bind.port(), config.http_bind.port());
    assert!(config.store_dir.is_absolute(), "the loader does not expand `~`");
    // The iGPU drives the display (spec 2.1, "Ignored devices").
    assert_eq!(config.ignore_devices, vec!["0000:80:00.0".to_owned()]);
}

/// The Gemma 4 plan with no card, as the factory of the `xe` build plans. A deploy test opens no engine.
struct PlanOnly;

impl Factory for PlanOnly {
    fn plan(&self, config: &toml::Table, devices: &[GroupDevice]) -> Result<Limits, PlanError> {
        nagaya::gemma4::plan(config, devices)
    }

    fn open(&self, _config: &toml::Table, _devices: &[GroupDevice]) -> Result<Box<dyn Engine>, OpenError> {
        panic!("a deploy test opens no engine")
    }
}

/// The plan of an LFM3 model, from its folder and no card.
struct Lfm3PlanOnly;

impl Factory for Lfm3PlanOnly {
    fn plan(&self, config: &toml::Table, devices: &[GroupDevice]) -> Result<Limits, PlanError> {
        nagaya::lfm3::plan(config, devices)
    }

    fn served_names(&self, engine: &str, config: &toml::Table) -> Option<Vec<String>> {
        nagaya::lfm3::served_names(engine, config)
    }

    fn open(&self, _config: &toml::Table, _devices: &[GroupDevice]) -> Result<Box<dyn Engine>, OpenError> {
        panic!("a deploy test opens no engine")
    }
}

/// The plan of an Inkling 2 model, from its folder and no card.
struct Inkling2PlanOnly;

impl Factory for Inkling2PlanOnly {
    fn plan(&self, config: &toml::Table, devices: &[GroupDevice]) -> Result<Limits, PlanError> {
        nagaya::inkling2::plan(config, devices)
    }

    fn served_names(&self, engine: &str, config: &toml::Table) -> Option<Vec<String>> {
        nagaya::inkling2::served_names(engine, config)
    }

    fn open(&self, _config: &toml::Table, _devices: &[GroupDevice]) -> Result<Box<dyn Engine>, OpenError> {
        panic!("a deploy test opens no engine")
    }
}

/// The plan of the speech engine, from its checkpoint and no card.
struct SpeechPlanOnly;

impl Factory for SpeechPlanOnly {
    fn plan(&self, config: &toml::Table, devices: &[GroupDevice]) -> Result<Limits, PlanError> {
        nagaya::qwen3tts::plan(config, devices)
    }

    fn open(&self, _config: &toml::Table, _devices: &[GroupDevice]) -> Result<Box<dyn Engine>, OpenError> {
        panic!("a deploy test opens no engine")
    }
}

/// The plan of the SDXL engine, from the headers of its checkpoint and no card.
struct ImagePlanOnly;

impl Factory for ImagePlanOnly {
    fn plan(&self, config: &toml::Table, devices: &[GroupDevice]) -> Result<Limits, PlanError> {
        nagaya::sdxl::plan(config, devices)
    }

    fn open(&self, _config: &toml::Table, _devices: &[GroupDevice]) -> Result<Box<dyn Engine>, OpenError> {
        panic!("a deploy test opens no engine")
    }
}

/// The plan of the EmbeddingGemma 2 engine, from the headers of its checkpoint and no card.
struct EmbeddingPlanOnly;

impl Factory for EmbeddingPlanOnly {
    fn plan(&self, config: &toml::Table, devices: &[GroupDevice]) -> Result<Limits, PlanError> {
        nagaya::embeddinggemma2::plan(config, devices)
    }

    fn open(&self, _config: &toml::Table, _devices: &[GroupDevice]) -> Result<Box<dyn Engine>, OpenError> {
        panic!("a deploy test opens no engine")
    }
}

/// True when the EmbeddingGemma 2 checkpoint is named, as the unit names it. Without it, the test skips.
fn embedding_checkpoint() -> bool {
    if std::env::var_os(nagaya::embeddinggemma2::MODEL_VARIABLE).is_some() {
        return true;
    }
    if std::env::var("NAGAYA_REQUIRE_MODELS").is_ok_and(|v| v == "1") {
        panic!("EMBEDDINGGEMMA2_MODEL_DIR is not set and NAGAYA_REQUIRE_MODELS is set; name the checkpoint");
    }
    eprintln!("skipped: EMBEDDINGGEMMA2_MODEL_DIR is not set; set it to the EmbeddingGemma 2 checkpoint directory");
    false
}

/// True when the SDXL checkpoint is named, as the unit names it. Without it, the test skips.
fn image_checkpoint() -> bool {
    if std::env::var_os(nagaya::sdxl::MODEL_VARIABLE).is_some() {
        return true;
    }
    if std::env::var("NAGAYA_REQUIRE_MODELS").is_ok_and(|v| v == "1") {
        panic!("SDXL_MODEL_DIR is not set and NAGAYA_REQUIRE_MODELS is set; name the SDXL checkpoint");
    }
    eprintln!("skipped: SDXL_MODEL_DIR is not set; set it to the SDXL base 1.0 checkpoint directory");
    false
}

/// True when the Qwen3-TTS checkpoint is named, as the unit names it. Without it, the test skips.
fn speech_checkpoint() -> bool {
    if std::env::var_os(nagaya::qwen3tts::MODEL_VARIABLE).is_some() {
        return true;
    }
    if std::env::var("NAGAYA_REQUIRE_MODELS").is_ok_and(|v| v == "1") {
        panic!("QWEN3TTS_MODEL_DIR is not set and NAGAYA_REQUIRE_MODELS is set; name the Qwen3-TTS checkpoint");
    }
    eprintln!("skipped: QWEN3TTS_MODEL_DIR is not set; set it to the Qwen3-TTS checkpoint directory");
    false
}

fn checkpoint() -> Option<PathBuf> {
    match std::env::var_os(nagaya::gemma4::MODEL_VARIABLE) {
        Some(dir) => Some(PathBuf::from(dir)),
        None if std::env::var("NAGAYA_REQUIRE_MODELS").is_ok_and(|v| v == "1") => {
            panic!("GEMMA4_MODEL_DIR is not set and NAGAYA_REQUIRE_MODELS is set; name the Gemma 4 checkpoint")
        }
        None => {
            eprintln!("skipped: GEMMA4_MODEL_DIR is not set; set it to the Gemma 4 checkpoint directory");
            None
        }
    }
}

/// True when each single file and each model folder that the profile names exists. Without one, the test skips; a
/// machine that does not hold the files is normal (AGENTS.md, "Tests that need a model file").
fn named_checkpoints(profile: &PlacementProfile) -> bool {
    let absent: Vec<String> = profile
        .engines
        .iter()
        .flat_map(|engine| ["checkpoint", "model_dir"].map(|key| engine.config.get(key)))
        .filter_map(|value| value.and_then(|value| value.as_str()))
        .filter(|path| !std::path::Path::new(path).exists())
        .map(str::to_owned)
        .collect();
    if absent.is_empty() {
        return true;
    }
    if std::env::var("NAGAYA_REQUIRE_MODELS").is_ok_and(|v| v == "1") {
        panic!("NAGAYA_REQUIRE_MODELS is set, and the profile names absent files: {absent:?}");
    }
    eprintln!("skipped: the profile names checkpoints that this machine lacks: {absent:?}");
    false
}

/// The profile that the admission test reads: the file of `NAGAYA_TEST_PROFILE`, or the B70 example. A machine with
/// two B70 cards sets the variable to its own profile, so the test plans from the models that the machine holds.
fn admitted_profile() -> PlacementProfile {
    match std::env::var_os("NAGAYA_TEST_PROFILE") {
        Some(path) => PlacementProfile::read(Path::new(&path))
            .unwrap_or_else(|error| panic!("NAGAYA_TEST_PROFILE names a profile that does not load: {error}")),
        None => b70_profile(),
    }
}

#[test]
fn the_b70_profile_admits_on_the_probed_b70_machine() {
    // The start path up to the open: the probe, the ignored iGPU, the plan and the ledger.
    let profile = admitted_profile();
    if checkpoint().is_none()
        || !speech_checkpoint()
        || !image_checkpoint()
        || !embedding_checkpoint()
        || !named_checkpoints(&profile)
    {
        return;
    }
    let config = b70_bootstrap();
    let mut inventory = FileProbe::new(repo().join("crates/nagaya/tests/fixtures/probe").join(B70))
        .probe()
        .unwrap();
    inventory.ignore(&config.ignore_devices).unwrap();
    for id in [0, 1] {
        assert!(!inventory.device(id).unwrap().ignored, "device {id} is a B70 card");
    }
    let mut registry = Registry::new();
    registry.register(nagaya::gemma4::KIND, Box::new(PlanOnly));
    registry.register(nagaya::qwen3tts::KIND, Box::new(SpeechPlanOnly));
    registry.register(nagaya::sdxl::KIND, Box::new(ImagePlanOnly));
    registry.register(nagaya::embeddinggemma2::KIND, Box::new(EmbeddingPlanOnly));
    registry.register(nagaya::lfm3::KIND, Box::new(Lfm3PlanOnly));
    registry.register(nagaya::inkling2::KIND, Box::new(Inkling2PlanOnly));
    // The admission runs the start rules that need no card: the plans, the ledger and the residency (spec 3.3a).
    let admitted = admit(&profile, &registry, &inventory, &mut Ledger::new()).expect("the B70 profile admits");
    assert_eq!(admitted.engines.len(), profile.engines.len());
    check_served_names(&profile, &admitted.engines);
    // What the engines that load at the start take of each device. A term names a place in the device list of its
    // engine (spec 2.4). The test reads no engine name and no count, so a new layout needs no change here.
    let mut at_start: std::collections::BTreeMap<u32, u64> = std::collections::BTreeMap::new();
    for (placement, engine) in profile.engines.iter().zip(&admitted.engines) {
        if placement.residency != Residency::Resident {
            continue;
        }
        for term in &engine.limits.memory.mandatory {
            if let Tier::Device(place) = term.tier {
                *at_start.entry(placement.devices[place as usize]).or_default() += term.bytes;
            }
        }
    }
    for (device, bytes) in &at_start {
        let budget = profile
            .budgets
            .iter()
            .find(|budget| budget.tiers.iter().any(|tier| tier.0 == Tier::Device(*device)))
            .unwrap_or_else(|| panic!("device {device} has a budget"));
        println!(
            "device {device}: {bytes} bytes at the start, of a budget of {}",
            budget.bytes
        );
        assert!(*bytes <= budget.bytes, "device {device}: {bytes} bytes at the start");
    }
    println!("unassigned at the start: {:?}", admitted.admission.unassigned);
}

/// Check the served names of the start (spec 2.3): each LFM3 engine serves its engine name, both in the profile check
/// and in the family plan of the council, and no two engines of the profile serve one name. Two engines that serve one
/// name make the start exit 3.
fn check_served_names(profile: &PlacementProfile, admitted: &[nagaya::admission::AdmittedEngine]) {
    let mut families = nagaya::serving::FamilyRegistry::new();
    families.register_with_objects("lfm3", nagaya::lfm3::open_family_with);
    let mut names: Vec<String> = Vec::new();
    for (placement, engine) in profile.engines.iter().zip(admitted) {
        assert_eq!(placement.name, engine.name);
        names.extend(engine.served.clone().unwrap_or_default());
        if placement.kind == nagaya::inkling2::KIND {
            assert_eq!(engine.served, Some(vec![engine.name.clone()]), "{}", engine.name);
        }
        if placement.kind != nagaya::lfm3::KIND {
            continue;
        }
        assert_eq!(engine.served, Some(vec![engine.name.clone()]), "{}", engine.name);
        let dir = PathBuf::from(placement.family["model_dir"].as_str().unwrap());
        let family = nagaya_family_lfm3::Lfm3Family::from_dir(&dir).unwrap();
        let mut identity = nagaya_abi::fake::FakeAlways::new().with_family("lfm3").identity();
        identity.model = match family.kind() {
            nagaya_family_lfm3::Kind::Text => "lfm3",
            nagaya_family_lfm3::Kind::Omni => "lfm3-omni",
        }
        .to_owned();
        identity.tokenizer_hash = family.tokenizer_hash().to_owned();
        let opened = nagaya::process::OpenedEngine {
            name: engine.name.clone(),
            thread: std::thread::current().id(),
            identity,
            limits: engine.limits.clone(),
            handoff: None,
        };
        let plan = families
            .plan(&opened, &placement.family)
            .unwrap()
            .expect("the LFM3 family is registered");
        assert_eq!(
            plan.config.model, engine.name,
            "the council serves the name of the profile check"
        );
    }
    println!("the served names that the profile check knows: {names:?}");
    let mut sorted = names.clone();
    sorted.sort_unstable();
    sorted.dedup();
    assert_eq!(sorted.len(), names.len(), "two engines serve one name: {names:?}");
}

#[test]
fn the_b70_unit_reads_its_config_and_the_checkpoints_and_hides_no_card() {
    let unit = b70_unit();
    check_restart_policy(&unit);
    let environment = environment(&unit);
    assert!(environment.contains(&CONFIG), "{environment:?}");
    assert!(environment.contains(&"GEMMA4_MODEL_DIR=/srv/models/gemma-4-26B-A4B"));
    assert!(environment.contains(
        &"QWEN3TTS_MODEL_DIR=%h/.cache/huggingface/hub/models--Qwen--Qwen3-TTS-12Hz-1.7B-VoiceDesign/snapshots/\
          5ecdb67327fd37bb2e042aab12ff7391903235d3"
    ));
    assert!(environment.contains(
        &"SDXL_MODEL_DIR=%h/.cache/huggingface/hub/models--stabilityai--stable-diffusion-xl-base-1.0/snapshots/\
          462165984030d82259a11f4367a4eed129e94a7b"
    ));
    assert!(environment.contains(
        &"EMBEDDINGGEMMA2_MODEL_DIR=%h/.cache/huggingface/hub/models--google--embeddinggemma-2/snapshots/\
          f9972ac22e696a105c482202646979e33e4b5a1e"
    ));
    assert!(environment.contains(
        &"INKLING2_MODEL_DIR=%h/.cache/huggingface/hub/models--thinkingmachines--Inkling-2-Mini/snapshots/\
          ed40e7da625f594fc9c4990f5f66be24873c22d7"
    ));
    // The engine finds its cards by PCI address, so no Level Zero variable may hide one.
    assert!(
        environment.iter().all(|value| !value.starts_with("ZE_")),
        "{environment:?}"
    );
    assert!(
        environment.iter().all(|value| !value.starts_with("QWEN38_")),
        "the B70 machine has no Qwen3.8 engine"
    );
}

#[test]
fn the_b70_unit_keeps_the_arenas_through_a_restart() {
    // Spec 10.2: systemd keeps the stored fds through a restart. The ceiling holds the 31 Gemma 4 slabs.
    let unit = b70_unit();
    let ceiling: usize = unit_value(&unit, "FileDescriptorStoreMax").parse().unwrap();
    assert!(
        ceiling >= 31,
        "the ceiling {ceiling} is smaller than the 31 slabs of the Gemma 4 engine"
    );
    assert_eq!(unit_value(&unit, "FileDescriptorStorePreserve"), "restart");
}

/// The values of the `ExecStartPre=` lines of a unit, in order.
fn exec_start_pre(unit: &str) -> Vec<&str> {
    unit.lines()
        .filter_map(|line| line.strip_prefix("ExecStartPre="))
        .collect()
}

/// Check that a unit waits for the address of its bootstrap config before the process starts.
fn check_address_wait(unit: &str, bootstrap: &Bootstrap) {
    let address = bootstrap.http_bind.ip();
    assert_eq!(
        bootstrap.gossip_bind.ip(),
        address,
        "the wait covers one address, so both binds must use it"
    );
    let wait = format!("%h/src/nagaya/deploy/wait-address.sh {address} 120");
    assert!(
        exec_start_pre(unit).contains(&wait.as_str()),
        "the unit needs `ExecStartPre={wait}`"
    );
    // A user unit cannot order itself after a system unit, so such an `After=` only misleads the reader.
    assert!(
        !unit_value(unit, "After").contains("tailscaled.service"),
        "a user unit cannot wait for the system unit tailscaled.service"
    );
}

#[test]
fn the_units_wait_for_the_address_of_their_config() {
    // After a boot, the address can come after the unit starts. Then a bind fails, and exit 3 keeps the unit down.
    check_address_wait(&unit(), &bootstrap());
    check_address_wait(&b70_unit(), &b70_bootstrap());
}

#[test]
fn the_address_wait_passes_a_present_address_and_fails_an_absent_one() {
    let script = deploy("wait-address.sh");
    let present = std::process::Command::new(&script)
        .args(["127.0.0.1", "1"])
        .output()
        .unwrap();
    assert!(present.status.success(), "{present:?}");
    // 192.0.2.1 is TEST-NET-1 (RFC 5737), so no machine of ours holds it.
    let absent = std::process::Command::new(&script)
        .args(["192.0.2.1", "1"])
        .output()
        .unwrap();
    assert_eq!(absent.status.code(), Some(1), "{absent:?}");
    let message = String::from_utf8_lossy(&absent.stderr);
    assert!(
        message.contains("192.0.2.1"),
        "the message names the address: {message}"
    );
}

fn spark_bootstrap() -> Bootstrap {
    Bootstrap::read(&deploy(SPARK).join("nagaya.toml")).unwrap()
}

fn spark_profile() -> PlacementProfile {
    PlacementProfile::read(&deploy(SPARK).join(PROFILE_FILE)).unwrap()
}

fn spark_unit() -> String {
    std::fs::read_to_string(deploy(SPARK).join("nagaya.service")).unwrap()
}

#[test]
fn the_dgx_spark_config_binds_an_example_address_and_an_absolute_store() {
    let config = spark_bootstrap();
    assert!(is_documentation_address(config.http_bind), "{}", config.http_bind);
    assert_eq!(config.http_bind.port(), 8091);
    assert_eq!(config.gossip_bind.ip(), config.http_bind.ip());
    assert_ne!(config.gossip_bind.port(), config.http_bind.port());
    assert!(config.store_dir.is_absolute(), "the loader does not expand `~`");
    assert!(config.ignore_devices.is_empty(), "the one GPU of the machine serves");
}

#[test]
fn the_dgx_spark_profile_names_one_resident_engine_of_four_slots_of_128k() {
    let profile = spark_profile();
    assert_eq!(profile.engines.len(), 1);
    let engine = &profile.engines[0];
    assert_eq!(engine.name, "inkling2-mini-gb10");
    assert_eq!(engine.kind, nagaya::inkling2_sm121::KIND);
    assert_eq!(engine.residency, Residency::Resident);
    assert_eq!(engine.devices, vec![0]);
    // The model folder is of this machine's layout, so the test points the config at an empty folder.
    let folder = tempfile::tempdir().unwrap();
    let mut table = engine.config.clone();
    table.insert(
        "model_dir".to_owned(),
        toml::Value::String(folder.path().display().to_string()),
    );
    // The drafter folder is of this machine's layout too: check its name, then point it at an empty folder.
    let drafter = table
        .get("drafter")
        .and_then(toml::Value::as_str)
        .expect("the example profile names a drafter");
    assert!(
        drafter.ends_with("models--incoai--Inkling-2-Mini-DFlash2/snapshots/4f9088ea66c21f2b99ed657d1941c306b03e84d2")
    );
    table.insert(
        "drafter".to_owned(),
        toml::Value::String(folder.path().display().to_string()),
    );
    let config = nagaya::inkling2_sm121::config(&table).unwrap();
    assert_eq!(config.slots, vec![131_072; 4]);
    assert_eq!(nagaya_mk_inkling2_sm121::spec::cache_name(config.cache), "e4m3");
    assert_eq!(
        engine.family.get("model_dir"),
        engine.config.get("model_dir"),
        "a resident engine's family table names the engine's model folder"
    );
    // The profile drafts (decided 2026-12-01, docs/gb10-research.md D1b): the DFlash2 drafter with `bf16` dense
    // weights (a drafter refuses `mxfp8`), and the threshold of sampled drafts that stage f measured.
    let (_, settings) = nagaya::serving::ServedSettings::split(&engine.family).unwrap();
    assert_eq!(settings.drafts_max_temperature, Some(1.0));
    let mut served = nagaya::council::ServiceConfig::new("inkling2-mini-gb10", "inkling2-mini-gb10");
    settings.apply(&mut served);
    assert!(served.drafts, "the example profile drafts");
    assert_eq!(served.drafts_max_temperature, 1.0);
    assert!(config.drafter.is_some(), "the example profile drafts");
    assert_eq!(nagaya_mk_inkling2_sm121::spec::dense_name(config.dense), "bf16");
    let store = profile.store.expect("an engine needs a [store] table (spec 4.1a)");
    assert!(store.nvme > 0);
    assert_eq!(store.objects, Some(200 << 30));
}

/// The plan of the engine, from the model folder and no GPU.
struct SparkPlanOnly;

impl Factory for SparkPlanOnly {
    fn plan(&self, config: &toml::Table, devices: &[GroupDevice]) -> Result<Limits, PlanError> {
        nagaya::inkling2_sm121::plan(config, devices)
    }

    fn served_names(&self, engine: &str, config: &toml::Table) -> Option<Vec<String>> {
        nagaya::inkling2_sm121::served_names(engine, config)
    }

    fn open(&self, _config: &toml::Table, _devices: &[GroupDevice]) -> Result<Box<dyn Engine>, OpenError> {
        panic!("a deploy test opens no engine")
    }
}

/// The DGX Spark profile admits on the probed GB10 machine. The plan reads the model folder and the drafter folder, so
/// the test takes them from `INKLING2_MODEL_DIR` and `DFLASH2_DIR`, and it skips when one is unset (AGENTS.md, "Tests
/// that need a model file").
#[test]
fn the_dgx_spark_profile_admits_on_the_probed_gb10_machine() {
    let Some(model) = std::env::var_os("INKLING2_MODEL_DIR") else {
        if std::env::var("NAGAYA_REQUIRE_MODELS").is_ok_and(|v| v == "1") {
            panic!("INKLING2_MODEL_DIR is not set and NAGAYA_REQUIRE_MODELS is set; name the Inkling 2 Mini folder");
        }
        eprintln!("skipped: INKLING2_MODEL_DIR is not set; set it to the Inkling 2 Mini folder");
        return;
    };
    let mut profile = spark_profile();
    let model = toml::Value::String(model.to_string_lossy().into_owned());
    let engine = &mut profile.engines[0];
    engine.config.insert("model_dir".to_owned(), model.clone());
    engine.family.insert("model_dir".to_owned(), model);
    // The plan reads the drafter's folder too (its `config.json` and the header of its weights).
    let Some(drafter) = std::env::var_os("DFLASH2_DIR") else {
        if std::env::var("NAGAYA_REQUIRE_MODELS").is_ok_and(|v| v == "1") {
            panic!("DFLASH2_DIR is not set and NAGAYA_REQUIRE_MODELS is set; name the DFlash2 drafter folder");
        }
        eprintln!("skipped: DFLASH2_DIR is not set; set it to the folder of the DFlash2 drafter");
        return;
    };
    assert!(
        engine.config.contains_key("drafter"),
        "the example profile names a drafter"
    );
    engine.config.insert(
        "drafter".to_owned(),
        toml::Value::String(drafter.to_string_lossy().into_owned()),
    );
    let inventory = FileProbe::new(repo().join("crates/nagaya/tests/fixtures/probe").join(SPARK))
        .probe()
        .unwrap();
    let mut registry = Registry::new();
    registry.register(nagaya::inkling2_sm121::KIND, Box::new(SparkPlanOnly));
    let admitted = admit(&profile, &registry, &inventory, &mut Ledger::new()).expect("the DGX Spark profile admits");
    assert_eq!(admitted.engines.len(), 1);
    assert_eq!(admitted.engines[0].served, Some(vec!["inkling2-mini-gb10".to_owned()]));
    let planned: u64 = admitted.engines[0]
        .limits
        .memory
        .mandatory
        .iter()
        .map(|term| term.bytes)
        .sum();
    let pool = [TierSpec::from(Tier::Device(0)), TierSpec::from(Tier::Host)];
    let budget = profile
        .budgets
        .iter()
        .find(|budget| budget.tiers == pool)
        .expect("one pool of unified memory");
    let store = profile.store.as_ref().unwrap().host.unwrap();
    for term in &admitted.engines[0].limits.memory.mandatory {
        println!("term {}: {} bytes", term.name, term.bytes);
    }
    println!(
        "the engine plans {planned} bytes; the store takes {store}; the pool is {}",
        budget.bytes
    );
    // Inkling 2 Mini with the drafter: the sum that the profile's comment and docs/deploy.md give.
    assert_eq!(planned, 29_895_437_320);
    assert!(planned + store <= budget.bytes);
    assert!(
        budget.bytes + FLOOR <= inventory.host_bytes,
        "the pool keeps the host safety floor free"
    );
}

#[test]
fn the_dgx_spark_unit_is_a_cuda_unit_with_the_restart_policy_and_the_address_wait() {
    let unit = spark_unit();
    check_restart_policy(&unit);
    check_address_wait(&unit, &spark_bootstrap());
    let environment = environment(&unit);
    assert!(environment.contains(&CONFIG), "{environment:?}");
    assert!(
        environment
            .iter()
            .all(|value| !value.starts_with("QWEN38_") && !value.starts_with("ZE_")),
        "the GB10 unit sets no variable of another engine: {environment:?}"
    );
}
