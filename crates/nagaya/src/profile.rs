//! The placement profile (spec 2.4).

use std::io::Write as _;
use std::path::{Path, PathBuf};

use nagaya_abi::{DeviceId, Tier};
use serde::{Deserialize, Serialize};

/// The name of the accepted profile file in the store directory.
pub const PROFILE_FILE: &str = "profile.toml";

/// The longest engine name in bytes. The gossip key `engine:<name>` stays within `MAX_KEY_BYTES`.
pub const MAX_ENGINE_NAME_BYTES: usize = 128;

const _: () = assert!("engine:".len() + MAX_ENGINE_NAME_BYTES <= crate::gossip::MAX_KEY_BYTES);

/// Check an engine name when a profile is read. The name goes into a gossip key, so it has the characters of a node
/// name (spec 2.1 note) and a length bound.
fn engine_name<'de, D: serde::Deserializer<'de>>(deserializer: D) -> Result<String, D::Error> {
    let name = String::deserialize(deserializer)?;
    check_engine_name(&name).map_err(serde::de::Error::custom)?;
    Ok(name)
}

fn check_engine_name(name: &str) -> Result<(), String> {
    if name.len() > MAX_ENGINE_NAME_BYTES {
        return Err(format!(
            "engine name `{name}` has {} bytes; the bound is {MAX_ENGINE_NAME_BYTES} bytes",
            name.len()
        ));
    }
    let valid = !name.is_empty()
        && name
            .chars()
            .all(|character| character.is_ascii_alphanumeric() || matches!(character, '.' | '_' | '-'));
    if valid {
        Ok(())
    } else {
        Err(format!(
            "engine name `{name}` is not valid; use letters, digits, `.`, `_` and `-`, and at least one character"
        ))
    }
}

/// A tier as the profile writes it: `host` or `device(i)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TierSpec(pub Tier);

impl From<Tier> for TierSpec {
    fn from(tier: Tier) -> Self {
        TierSpec(tier)
    }
}

impl From<TierSpec> for Tier {
    fn from(spec: TierSpec) -> Self {
        spec.0
    }
}

impl std::fmt::Display for TierSpec {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.0 {
            Tier::Host => write!(formatter, "host"),
            Tier::Device(id) => write!(formatter, "device({id})"),
        }
    }
}

impl std::str::FromStr for TierSpec {
    type Err = String;

    fn from_str(text: &str) -> Result<Self, Self::Err> {
        if text == "host" {
            return Ok(TierSpec(Tier::Host));
        }
        let index = text
            .strip_prefix("device(")
            .and_then(|rest| rest.strip_suffix(')'))
            .ok_or_else(|| format!("tier `{text}` is not valid; write `host` or `device(<n>)`"))?;
        let id = index
            .parse::<DeviceId>()
            .map_err(|_| format!("tier `{text}` is not valid; write `host` or `device(<n>)`"))?;
        Ok(TierSpec(Tier::Device(id)))
    }
}

impl Serialize for TierSpec {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(&self.to_string())
    }
}

impl<'de> Deserialize<'de> for TierSpec {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let text = String::deserialize(deserializer)?;
        text.parse().map_err(serde::de::Error::custom)
    }
}

/// One engine in the profile.
#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(try_from = "PlacementInput")]
pub struct EnginePlacement {
    /// The engine name. It has the characters of a node name and at most `MAX_ENGINE_NAME_BYTES` bytes.
    pub name: String,
    /// The engine kind, which selects the factory.
    pub kind: String,
    /// The devices of the engine's device group.
    pub devices: Vec<DeviceId>,
    /// The engine's own config (ABI "Rust shape").
    pub config: toml::Table,
    /// The files of the engine's family library (spec 11.3, "The engine registry"). The family opens from this
    /// table and from the engine identity.
    pub family: toml::Table,
    /// The files of the lab routes, such as the lens of the served model (`docs/lab.md`, "The rules of the J-Lens").
    /// An entry with no lab table writes no key.
    #[serde(skip_serializing_if = "toml::Table::is_empty")]
    pub lab: toml::Table,
    /// Optional aliases of the served model (spec 2.3, 2.4). Shared aliases fail over across holders in deterministic
    /// `(tier, model, node)` order. An entry with no alias writes no key.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub aliases: Vec<String>,
    /// The engine's share of the spare memory (D9).
    pub share: u64,
    /// When the engine is loaded (spec 3.3a). The default is `resident`, and a resident entry writes no key.
    #[serde(skip_serializing_if = "Residency::is_resident")]
    pub residency: Residency,
    /// True for an engine that no load and no unload removes (spec 3.3a, "Explicit layout"). A pinned engine is
    /// resident. An entry that is not pinned writes no key.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub pinned: bool,
}

/// An `[[engines]]` entry as it is written, before the check of the keys that are gone.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PlacementInput {
    #[serde(deserialize_with = "engine_name")]
    name: String,
    kind: String,
    devices: Vec<DeviceId>,
    #[serde(default)]
    config: toml::Table,
    #[serde(default)]
    family: toml::Table,
    #[serde(default)]
    lab: toml::Table,
    #[serde(default)]
    aliases: Vec<String>,
    share: u64,
    #[serde(default)]
    residency: Residency,
    #[serde(default)]
    pinned: bool,
    /// A key that is gone (spec 3.3a, "Explicit layout"). A profile that names it does not parse.
    #[serde(default)]
    idle_unload_s: Option<serde::de::IgnoredAny>,
    /// A key that is gone (spec 12.1). The canary holds the bits of an engine now (spec 8.1).
    #[serde(default)]
    pin_identity: Option<serde::de::IgnoredAny>,
}

impl TryFrom<PlacementInput> for EnginePlacement {
    type Error = String;

    fn try_from(input: PlacementInput) -> Result<Self, String> {
        if input.idle_unload_s.is_some() {
            return Err(format!(
                "engine `{}` names `idle_unload_s`, and the key is gone: no idle time unloads an engine (spec 3.3a, \
                 \"Explicit layout\"); remove the key, and unload the engine with the unload route",
                input.name
            ));
        }
        if input.pin_identity.is_some() {
            return Err(format!(
                "engine `{}` names `pin_identity`, and the key is gone: the canary of the engine checks its bits (spec \
                 8.1); remove the key from the profile",
                input.name
            ));
        }
        let mut seen_aliases = std::collections::BTreeSet::new();
        for alias in &input.aliases {
            check_engine_name(alias).map_err(|_| {
                format!(
                    "alias `{alias}` of engine `{}` is not valid; use letters, digits, `.`, `_` and `-`, 1 to \
                     {MAX_ENGINE_NAME_BYTES} bytes",
                    input.name
                )
            })?;
            if !seen_aliases.insert(alias.as_str()) {
                return Err(format!(
                    "engine `{}` declares the alias `{alias}` more than once; remove the duplicate",
                    input.name
                ));
            }
        }
        Ok(EnginePlacement {
            name: input.name,
            kind: input.kind,
            devices: input.devices,
            config: input.config,
            family: input.family,
            lab: input.lab,
            aliases: input.aliases,
            share: input.share,
            residency: input.residency,
            pinned: input.pinned,
        })
    }
}

/// When an engine is loaded (spec 3.3a).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Residency {
    /// The engine opens at start. It unloads only by the unload route or a profile change.
    #[default]
    Resident,
    /// The engine opens at a load (spec 3.3b). It unloads by the unload route or a profile change.
    OnDemand,
}

impl Residency {
    /// True for `resident`, the default.
    pub fn is_resident(&self) -> bool {
        *self == Residency::Resident
    }
}

/// One budget in the profile (spec 4.1).
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct BudgetSpec {
    /// The tiers that share this budget.
    pub tiers: Vec<TierSpec>,
    /// The byte target.
    pub bytes: u64,
}

/// The store's budgets in the profile (spec 4.1 rule).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct StoreSpec {
    /// The NVMe budget in bytes.
    pub nvme: u64,
    /// The host-memory budget in bytes. Without it, the budget is the unassigned host bytes (spec 4.4 step 4).
    #[serde(default)]
    pub host: Option<u64>,
    /// The most interval copies that the store keeps in host memory (spec 6.13). Zero, the default, means the
    /// store refuses them.
    #[serde(default)]
    pub interval_copies: u32,
    /// The budget of objects in bytes, apart from `nvme` (spec 6.15). Without it, the process holds no objects.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub objects: Option<u64>,
}

/// The CPU group of the profile (spec 3.2c).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct CpuSpec {
    /// The threads of the group's workers. The process checks it against the pool set (spec 3.2a) at the start.
    pub threads: u32,
}

/// A machine's placement profile (spec 2.4).
#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(try_from = "ProfileInput")]
pub struct PlacementProfile {
    /// The engines.
    pub engines: Vec<EnginePlacement>,
    /// The budgets.
    pub budgets: Vec<BudgetSpec>,
    /// The store's budgets. A profile with engines must name them (spec 4.1 rule).
    #[serde(default)]
    pub store: Option<StoreSpec>,
    /// The CPU group (spec 3.2c): present when and only when the profile has an engine with `devices = []`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cpu: Option<CpuSpec>,
}

/// A profile as it is written, before the rules of the CPU group.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ProfileInput {
    engines: Vec<EnginePlacement>,
    budgets: Vec<BudgetSpec>,
    #[serde(default)]
    store: Option<StoreSpec>,
    #[serde(default)]
    cpu: Option<CpuSpec>,
}

impl TryFrom<ProfileInput> for PlacementProfile {
    type Error = String;

    fn try_from(input: ProfileInput) -> Result<Self, String> {
        let cpu_engine = input.engines.iter().find(|e| e.devices.is_empty());
        match (cpu_engine, input.cpu) {
            (Some(e), None) => {
                return Err(format!(
                    "engine `{}` has `devices = []`, so it runs in the CPU group, and the profile has no `[cpu]` table; \
                     add `[cpu]` with `threads` (spec 3.2c)",
                    e.name
                ));
            }
            (None, Some(_)) => {
                return Err(
                    "the profile has a `[cpu]` table and no engine with `devices = []`; remove the table, or \
                     add a CPU engine (spec 3.2c)"
                        .to_owned(),
                );
            }
            (_, Some(CpuSpec { threads: 0 })) => {
                return Err("`[cpu] threads` is 0; the CPU group needs at least 1 thread (spec 3.2c)".to_owned());
            }
            _ => {}
        }
        Ok(PlacementProfile {
            engines: input.engines,
            budgets: input.budgets,
            store: input.store,
            cpu: input.cpu,
        })
    }
}

/// A profile that cannot be read, parsed or written.
#[derive(Debug)]
pub enum ProfileError {
    /// The file could not be read.
    Read {
        /// The file path.
        path: PathBuf,
        /// The read error.
        source: std::io::Error,
    },
    /// The text is not a valid profile.
    Parse {
        /// The parser's message.
        message: String,
    },
    /// The profile cannot be written as TOML.
    Serialize {
        /// The serializer's message.
        message: String,
    },
    /// The file could not be written.
    Write {
        /// The file path.
        path: PathBuf,
        /// The write error.
        source: std::io::Error,
    },
}

impl std::fmt::Display for ProfileError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ProfileError::Read { path, source } => {
                write!(
                    formatter,
                    "cannot read the placement profile `{}`: {source}",
                    path.display()
                )
            }
            ProfileError::Parse { message } => {
                write!(formatter, "the placement profile is not valid: {message}")
            }
            ProfileError::Serialize { message } => {
                write!(formatter, "cannot make the placement profile text: {message}")
            }
            ProfileError::Write { path, source } => {
                write!(
                    formatter,
                    "cannot write the placement profile `{}`: {source}",
                    path.display()
                )
            }
        }
    }
}

impl std::error::Error for ProfileError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            ProfileError::Read { source, .. } | ProfileError::Write { source, .. } => Some(source),
            ProfileError::Parse { .. } | ProfileError::Serialize { .. } => None,
        }
    }
}

impl PlacementProfile {
    /// Parse a profile from TOML text.
    pub fn parse(text: &str) -> Result<Self, ProfileError> {
        toml::from_str(text).map_err(|error| ProfileError::Parse {
            message: error.to_string(),
        })
    }

    /// Read a profile from a TOML file.
    pub fn read(path: &Path) -> Result<Self, ProfileError> {
        let text = std::fs::read_to_string(path).map_err(|source| ProfileError::Read {
            path: path.to_owned(),
            source,
        })?;
        Self::parse(&text)
    }

    /// Read the accepted profile of a machine from its store directory.
    pub fn read_active(store_dir: &Path) -> Result<Self, ProfileError> {
        Self::read(&store_dir.join(PROFILE_FILE))
    }

    /// Write this profile as the accepted profile of a machine, atomically: a temporary file, then a rename.
    pub fn write(&self, store_dir: &Path) -> Result<PathBuf, ProfileError> {
        let path = store_dir.join(PROFILE_FILE);
        let temporary = store_dir.join(format!("{PROFILE_FILE}.tmp"));
        let text = self.to_toml()?;
        let write_error = |source| ProfileError::Write {
            path: temporary.clone(),
            source,
        };
        let mut file = std::fs::File::create(&temporary).map_err(write_error)?;
        file.write_all(text.as_bytes()).map_err(write_error)?;
        file.sync_all().map_err(write_error)?;
        drop(file);
        std::fs::rename(&temporary, &path).map_err(|source| ProfileError::Write {
            path: path.clone(),
            source,
        })?;
        std::fs::File::open(store_dir)
            .and_then(|directory| directory.sync_all())
            .map_err(|source| ProfileError::Write {
                path: path.clone(),
                source,
            })?;
        Ok(path)
    }

    /// Make the profile's TOML text.
    pub fn to_toml(&self) -> Result<String, ProfileError> {
        toml::to_string(self).map_err(|error| ProfileError::Serialize {
            message: error.to_string(),
        })
    }
}
