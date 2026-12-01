//! The settings of a served model in `[engines.family]` (spec 6.14, "Drafts are a setting of the served model"; DFlash2
//! design 6.4): `drafts` and `drafts_max_temperature` reach the service config of the plan, and the opener of the
//! family reads the table without them.

use std::sync::{Arc, Mutex};

use nagaya::process::OpenedEngine;
use nagaya::serving::{FamilyRegistry, OpenedFamily, ServedName};
use nagaya_abi::Engine;
use nagaya_abi::fake::FakeAlways;
use nagaya_family_toy::ToyFamily;

fn table(text: &str) -> toml::Table {
    text.parse().unwrap()
}

/// A registry whose `toy` opener records each table that it reads.
fn registry(seen: Arc<Mutex<Vec<toml::Table>>>) -> FamilyRegistry {
    let mut registry = FamilyRegistry::new();
    registry.register("toy", move |_, table| {
        seen.lock().unwrap().push(table.clone());
        Ok(OpenedFamily {
            family: Arc::new(ToyFamily::new()),
            tokenizer_hash: None,
            speech: None,
            served: ServedName::Engine,
        })
    });
    registry
}

fn opened() -> OpenedEngine {
    let fake = FakeAlways::new().with_family("toy");
    OpenedEngine {
        name: "toy-engine".to_owned(),
        thread: std::thread::current().id(),
        identity: fake.identity(),
        limits: fake.limits(),
        handoff: None,
    }
}

#[test]
fn the_drafts_settings_reach_the_service_and_not_the_family() {
    let seen = Arc::new(Mutex::new(Vec::new()));
    let registry = registry(Arc::clone(&seen));
    let plan = registry
        .plan(
            &opened(),
            &table("files = \"/f\"\ndrafts = false\ndrafts_max_temperature = 0.7"),
        )
        .unwrap()
        .unwrap();
    assert!(!plan.config.drafts);
    assert_eq!(plan.config.drafts_max_temperature, 0.7);
    assert_eq!(seen.lock().unwrap().pop(), Some(table("files = \"/f\"")));
    // With no key the service keeps its defaults: drafts on, greedy only.
    let plan = registry.plan(&opened(), &table("files = \"/f\"")).unwrap().unwrap();
    assert!(plan.config.drafts);
    assert_eq!(plan.config.drafts_max_temperature, 0.0);
    // A bad value refuses the plan with the engine and the key named.
    let Err(error) = registry.plan(&opened(), &table("drafts = \"yes\"")) else {
        panic!("a string serves as `drafts`");
    };
    assert!(error.contains("toy-engine") && error.contains("`drafts`"), "{error}");
}
