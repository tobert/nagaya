//! Host tests for the `mk-qwen4-gfx1151` factory config, planning, and `qwen4` family registry (spec 2.4, 11.3).
//! Runs with no GPU and no ROCm toolchain.

use std::path::PathBuf;

use nagaya::admission::{Factory, GroupDevice, OpenErrorKind};
use nagaya::qwen4::{self, Qwen4Config, Qwen4Factory};
use nagaya::serving::FamilyRegistry;
use nagaya_abi::Limits;
use nagaya_mk_qwen4_gfx1151::{DEFAULT_SLOT_CLASSES, HeadFormat, KvFormat, Qwen4Error, SlotClass};

fn table(src: &str) -> toml::Table {
    src.parse().expect("valid TOML table")
}

fn one_device() -> Vec<GroupDevice> {
    vec![GroupDevice {
        id: 0,
        name: "gfx1151".to_owned(),
        pci_address: "0000:c2:00.0".to_owned(),
        memory_bytes: 133_143_986_176,
    }]
}

#[test]
fn config_parse_defaults_and_custom_slots_work() {
    let empty = Qwen4Config::parse(&table("")).expect("empty config uses defaults");
    assert_eq!(empty.model_dir, None);
    assert_eq!(empty.weights_bytes, 37_876_834_304);
    assert_eq!(
        empty.weights_bytes,
        nagaya_mk_qwen4_gfx1151::planned_arena_bytes(HeadFormat::Bf16)
    );
    // QWEN4_HEAD8 is unset in the test environment: the BF16 head.
    assert_eq!(empty.head, HeadFormat::Bf16);
    // QWEN4_KV_F16 is unset in the test environment: f32 K and V cells.
    assert_eq!(empty.kv, KvFormat::F32);
    assert_eq!(empty.slots, DEFAULT_SLOT_CLASSES);
    assert!(!empty.mtp);

    let custom = Qwen4Config::parse(&table(
        r#"
model_dir = "/srv/models/Qwen4-35B-A3B-FP8"
weights_bytes = 37882000000
mtp = true
slots = [
    { count = 2, capacity = 4096 },
    { count = 2, capacity = 65536 },
]
"#,
    ))
    .expect("custom config");
    assert_eq!(custom.model_dir, Some(PathBuf::from("/srv/models/Qwen4-35B-A3B-FP8")));
    assert_eq!(custom.weights_bytes, 37_882_000_000);
    assert!(custom.mtp);
    assert_eq!(
        custom.slots,
        vec![
            SlotClass {
                count: 2,
                capacity: 4096,
            },
            SlotClass {
                count: 2,
                capacity: 65_536,
            },
        ]
    );
}

#[test]
fn config_parse_refuses_unknown_keys_and_bad_slots() {
    let err = Qwen4Config::parse(&table("unknown_key = 1")).unwrap_err();
    assert!(err.message.contains("unknown key `unknown_key`"), "{err}");

    let err = Qwen4Config::parse(&table("weights_bytes = 0")).unwrap_err();
    assert!(err.message.contains("weights_bytes"), "{err}");

    let err = Qwen4Config::parse(&table("slots = []")).unwrap_err();
    assert!(err.message.contains("at least one slot class"), "{err}");

    let err = Qwen4Config::parse(&table("slots = [{ count = 1, capacity = 4096, extra = 2 }]")).unwrap_err();
    assert!(err.message.contains("unknown key `extra`"), "{err}");

    let err = Qwen4Config::parse(&table("model_dir = \"\"")).unwrap_err();
    assert!(err.message.contains("must not be empty"), "{err}");

    let err = Qwen4Config::parse(&table("mtp = \"yes\"")).unwrap_err();
    assert!(err.message.contains("boolean"), "{err}");

    let limits_mtp = nagaya_mk_qwen4_gfx1151::plan_with_mtp(
        nagaya_mk_qwen4_gfx1151::planned_arena_bytes(HeadFormat::Bf16),
        &DEFAULT_SLOT_CLASSES,
        true,
        HeadFormat::Bf16,
        KvFormat::F32,
    )
    .expect("plan_with_mtp");
    limits_mtp.check().expect("MTP limits ABI check");
    assert!(limits_mtp.capabilities.contains(&nagaya_abi::Capability::Drafts));
    assert!(limits_mtp.drafts.as_ref().is_some_and(|d| d.rows_exact && d.max_k == 3));
    assert_eq!(limits_mtp.max_logit_rows, 4);
    assert!(limits_mtp.memory.mandatory.iter().any(|t| t.name == "mtp"));
}

#[test]
fn plan_refuses_wrong_device_count_wrong_device_id_wrong_weights_and_missing_dir() {
    let factory = Qwen4Factory;
    let err = factory.plan(&table(""), &[]).unwrap_err();
    assert!(err.message.contains("exactly one device"), "{err}");

    let dev1 = vec![GroupDevice {
        id: 1,
        name: "gfx1151".to_owned(),
        pci_address: "0000:c3:00.0".to_owned(),
        memory_bytes: 133_143_986_176,
    }];
    let err = factory.plan(&table(""), &dev1).unwrap_err();
    assert!(err.message.contains("HIP device 0"), "{err}");

    let wrong_weights = table("weights_bytes = 12345");
    let err = factory.plan(&wrong_weights, &one_device()).unwrap_err();
    assert!(err.message.contains("37876834304"), "{err}");

    let missing = table("model_dir = \"/nonexistent/qwen4/path\"");
    let err = factory.plan(&missing, &one_device()).unwrap_err();
    assert!(err.message.contains("not a directory"), "{err}");

    let names = factory.served_names("qwen4", &table("model_dir = \"/srv/models/Qwen4-35B-A3B-FP8\""));
    assert_eq!(names, Some(vec!["Qwen4-35B-A3B-FP8".to_owned()]));
}

#[test]
fn open_error_and_weights_problem_map_error_kinds_correctly() {
    let canary = qwen4::open_error(Qwen4Error::canary("hash mismatch"));
    assert_eq!(canary.kind, OpenErrorKind::Canary);
    assert_eq!(canary.message, "hash mismatch");

    let other = qwen4::open_error(Qwen4Error::new("io error"));
    assert_eq!(other.kind, OpenErrorKind::Other);
    assert_eq!(other.message, "io error");

    let limits_with_weights = |bytes: Option<u64>| -> Limits {
        let mut limits = nagaya_mk_qwen4_gfx1151::plan(
            nagaya_mk_qwen4_gfx1151::planned_arena_bytes(HeadFormat::Bf16),
            &DEFAULT_SLOT_CLASSES,
        )
        .expect("plan");
        match bytes {
            Some(b) => {
                limits
                    .memory
                    .mandatory
                    .iter_mut()
                    .find(|t| t.name == "weights")
                    .expect("weights term")
                    .bytes = b;
            }
            None => {
                limits.memory.mandatory.retain(|t| t.name != "weights");
            }
        }
        limits
    };

    let a = limits_with_weights(Some(100));
    let b = limits_with_weights(Some(100));
    let c = limits_with_weights(Some(200));
    let none = limits_with_weights(None);

    assert!(qwen4::weights_problem(&a, &b).is_ok());
    let mismatch = qwen4::weights_problem(&a, &c).unwrap_err();
    assert_eq!(mismatch.kind, OpenErrorKind::PartSize);
    assert!(mismatch.message.contains("200"), "{mismatch}");

    let missing = qwen4::weights_problem(&none, &a).unwrap_err();
    assert_eq!(missing.kind, OpenErrorKind::Other);
    assert!(missing.message.contains("no weights term"), "{missing}");
}

#[test]
fn family_registry_compiles_in_qwen4_and_refuses_unknown_family_keys() {
    let registry = FamilyRegistry::compiled_in();
    let dummy_id = nagaya_abi::Identity {
        model: "Qwen4-35B-A3B-FP8".to_owned(),
        family: "qwen4".to_owned(),
        checkpoint_digest: "spot-sha256:00".to_owned(),
        tokenizer_hash: "sha256:00".to_owned(),
        template: "qwen4-chat".to_owned(),
        numbers: Default::default(),
        plan_table: "none".to_owned(),
        bit_settings: Vec::new(),
        canary_hash: String::new(),
        build: Default::default(),
    };
    let limits = nagaya_mk_qwen4_gfx1151::plan(
        nagaya_mk_qwen4_gfx1151::planned_arena_bytes(HeadFormat::Bf16),
        &DEFAULT_SLOT_CLASSES,
    )
    .expect("plan");
    let opened = nagaya::process::OpenedEngine {
        name: "qwen4".to_owned(),
        thread: std::thread::current().id(),
        identity: dummy_id.clone(),
        limits,
        handoff: None,
    };
    // Exercise `FamilyRegistry::compiled_in()` directly so deleting the registration breaks this test.
    let err = registry
        .plan(&opened, &table("bad_key = 1"))
        .err()
        .expect("registered qwen4 opener must run and reject unknown key");
    assert!(err.contains("unknown key `bad_key`"), "{err}");

    let err = qwen4::open_family(&dummy_id, &table("model_dir = \"\""))
        .err()
        .expect("empty model_dir must fail");
    assert!(err.contains("must not be empty"), "{err}");
}

#[cfg(feature = "hip")]
#[test]
fn hip_build_registers_qwen4_in_compiled_in_registry() {
    let registry = nagaya::admission::Registry::compiled_in();
    assert!(registry.factory(qwen4::KIND).is_some());
    let only = nagaya::admission::Registry::with_qwen4();
    assert!(only.factory(qwen4::KIND).is_some());
    assert!(only.factory("fake").is_none());
}

#[test]
fn plan_and_family_succeed_on_real_checkpoint_when_present() {
    let dir = match std::env::var("QWEN4_MODEL_DIR") {
        Ok(d) if !d.is_empty() => PathBuf::from(d),
        _ => {
            if std::env::var("NAGAYA_REQUIRE_MODELS").as_deref() == Ok("1") {
                panic!("NAGAYA_REQUIRE_MODELS=1 but QWEN4_MODEL_DIR is unset");
            }
            return;
        }
    };
    let cfg = table(&format!("model_dir = {:?}", dir.display().to_string()));
    let limits = qwen4::plan(&cfg, &one_device()).expect("plan on real Qwen4 checkpoint");
    limits.check().expect("ABI check");
    let total_mandatory: u64 = limits.memory.mandatory.iter().map(|t| t.bytes).sum();
    assert!(
        total_mandatory < (112u64 << 30),
        "default Qwen4 mandatory {total_mandatory} must fit 112 GiB pool"
    );

    let dummy_id = nagaya_abi::Identity {
        model: "Qwen4-35B-A3B-FP8".to_owned(),
        family: "qwen4".to_owned(),
        checkpoint_digest: "spot-sha256:00".to_owned(),
        tokenizer_hash: "sha256:00".to_owned(),
        template: "qwen4-chat".to_owned(),
        numbers: Default::default(),
        plan_table: "none".to_owned(),
        bit_settings: Vec::new(),
        canary_hash: String::new(),
        build: Default::default(),
    };
    let opened = qwen4::open_family(&dummy_id, &cfg).expect("open Qwen4Family from real model_dir");
    assert_eq!(opened.family.vocab_size(), 248_320);
    assert!(opened.tokenizer_hash.as_deref().unwrap_or("").starts_with("sha256:"));
}

#[test]
fn lab_files_registers_qwen4_model_dir_and_refuses_jlens_table() {
    let ok = nagaya::profile::PlacementProfile::parse(
        r#"
        [[engines]]
        name = "qwen4"
        kind = "mk-qwen4-gfx1151"
        devices = [0]
        share = 1
        residency = "resident"
        [engines.config]
        model_dir = "/models/qwen4"
        [[budgets]]
        tiers = ["device(0)"]
        bytes = 1000
        "#,
    )
    .expect("valid profile");
    let (folders, lenses) = nagaya::serving::lab_files(&ok).expect("lab_files accepts qwen4");
    assert_eq!(folders.get("qwen4"), Some(&PathBuf::from("/models/qwen4")));
    assert!(lenses.is_empty());

    let with_lab = nagaya::profile::PlacementProfile::parse(
        r#"
        [[engines]]
        name = "qwen4"
        kind = "mk-qwen4-gfx1151"
        devices = [0]
        share = 1
        residency = "resident"
        [engines.config]
        model_dir = "/models/qwen4"
        [engines.lab]
        jlens = "/models/qwen4/jlens.safetensors"
        [[budgets]]
        tiers = ["device(0)"]
        bytes = 1000
        "#,
    )
    .expect("valid profile with lab");
    let err = nagaya::serving::lab_files(&with_lab).unwrap_err();
    assert!(err.contains("[engines.lab]"), "{err}");
}
