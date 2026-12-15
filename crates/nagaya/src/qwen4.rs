//! The Qwen4-35B-A3B-FP8 (`mk-qwen4-gfx1151`) engine factory and `qwen4` family opener (milestone 38, spec 2.4, 11.3).
//!
//! Config parsing, `plan`, and family loading build with no GPU and no ROCm toolchain. Opening the GPU engine links
//! `libqwen4engine.a` under `--features hip`.

use std::path::PathBuf;
use std::sync::Arc;

use nagaya_abi::{Engine, Identity, Limits};
use nagaya_mk_qwen4_gfx1151::{
    DEFAULT_SLOT_CLASSES, HeadFormat, KvFormat, Qwen4Error, Qwen4ErrorKind, Qwen4Paths, SlotClass,
};

use crate::admission::{Factory, GroupDevice, OpenError, OpenErrorKind, PlanError};
use crate::serving::{OpenedFamily, ServedName};

/// Engine kind registered in placement profiles (`docs/engine-abi.md` "Qwen4").
pub const KIND: &str = nagaya_mk_qwen4_gfx1151::spec::KIND;

/// Optional key in `[engines.config]` naming the weight arena size in bytes (defaults to `planned_arena_bytes(head)`
/// for the `lm_head` storage that `QWEN4_HEAD8` selects).
pub const WEIGHTS_KEY: &str = "weights_bytes";

/// Optional key in `[engines.config]` and `[engines.family]` naming the model folder (defaults to `QWEN4_MODEL_DIR`).
pub const MODEL_DIR_KEY: &str = "model_dir";

/// Optional key in `[engines.config]` naming slot classes (`[{ count = 2, capacity = 32768 }, ...]`).
pub const SLOTS_KEY: &str = "slots";

/// Optional key in `[engines.config]` enabling 1-layer MTP speculative drafting (defaults to `false`).
pub const MTP_KEY: &str = "mtp";

/// Parsed configuration of a `mk-qwen4-gfx1151` placement entry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Qwen4Config {
    pub model_dir: Option<PathBuf>,
    pub weights_bytes: u64,
    pub slots: Vec<SlotClass>,
    pub mtp: bool,
    /// `lm_head` storage the engine opens with: `QWEN4_HEAD8` of this process (`nagaya_mk_qwen4_gfx1151::head_format`).
    /// The weight arena and the `"mtp"` term depend on it.
    pub head: HeadFormat,
    /// Storage of the attention K and V cells the engine opens with: `QWEN4_KV_F16` of this process
    /// (`nagaya_mk_qwen4_gfx1151::kv_format`). The slot bytes and the `"context"` term depend on it.
    pub kv: KvFormat,
}

impl Qwen4Config {
    /// Parse `[engines.config]` for `mk-qwen4-gfx1151`, refusing unknown keys or invalid slot shapes, with the
    /// `lm_head` storage that `QWEN4_HEAD8` and the K and V storage that `QWEN4_KV_F16` in the environment select
    /// (each refused when it is not `0` or `1`).
    pub fn parse(config: &toml::Table) -> Result<Self, PlanError> {
        let knob = |e: Qwen4Error| PlanError {
            message: e.message().to_owned(),
        };
        let head = nagaya_mk_qwen4_gfx1151::head_format().map_err(knob)?;
        let kv = nagaya_mk_qwen4_gfx1151::kv_format().map_err(knob)?;
        Self::parse_with(config, head, kv)
    }

    /// `parse` with an explicit `lm_head` storage `head` and K and V storage `kv`.
    pub fn parse_with(config: &toml::Table, head: HeadFormat, kv: KvFormat) -> Result<Self, PlanError> {
        let fail = |message: String| PlanError { message };
        for key in config.keys() {
            if !matches!(key.as_str(), WEIGHTS_KEY | MODEL_DIR_KEY | SLOTS_KEY | MTP_KEY) {
                return Err(fail(format!(
                    "the config of `{KIND}` has unknown key `{key}`; allowed keys are `{MODEL_DIR_KEY}`, \
                     `{WEIGHTS_KEY}`, `{SLOTS_KEY}`, and `{MTP_KEY}`"
                )));
            }
        }
        let model_dir = match config.get(MODEL_DIR_KEY) {
            None => None,
            Some(value) => {
                let text = value.as_str().ok_or_else(|| {
                    fail(format!(
                        "`{MODEL_DIR_KEY}` in the config of `{KIND}` must be a string path; got {value}"
                    ))
                })?;
                if text.is_empty() {
                    return Err(fail(format!(
                        "`{MODEL_DIR_KEY}` in the config of `{KIND}` must not be empty"
                    )));
                }
                Some(PathBuf::from(text))
            }
        };
        let weights_bytes = match config.get(WEIGHTS_KEY) {
            None => nagaya_mk_qwen4_gfx1151::planned_arena_bytes(head),
            Some(value) => match value.as_integer().and_then(|n| u64::try_from(n).ok()) {
                Some(bytes) if bytes > 0 => bytes,
                _ => {
                    return Err(fail(format!(
                        "`{WEIGHTS_KEY}` in the config of `{KIND}` must be a positive integer byte count; got {value}"
                    )));
                }
            },
        };
        let slots = match config.get(SLOTS_KEY) {
            None => DEFAULT_SLOT_CLASSES.to_vec(),
            Some(value) => parse_slots(value)?,
        };
        let mtp = match config.get(MTP_KEY) {
            None => false,
            Some(value) => value.as_bool().ok_or_else(|| {
                fail(format!(
                    "`{MTP_KEY}` in the config of `{KIND}` must be a boolean; got {value}"
                ))
            })?,
        };
        Ok(Self {
            model_dir,
            weights_bytes,
            slots,
            mtp,
            head,
            kv,
        })
    }

    /// Resolve model paths from `[engines.config].model_dir` or `QWEN4_MODEL_DIR`.
    pub fn paths(&self) -> Result<Qwen4Paths, PlanError> {
        match &self.model_dir {
            Some(dir) => Ok(Qwen4Paths::from_dir(dir)),
            None => Qwen4Paths::from_env().map_err(|e| PlanError {
                message: e.message().to_owned(),
            }),
        }
    }
}

/// Resolve the model directory of a `mk-qwen4-gfx1151` engine config (`[engines.config].model_dir` or
/// `QWEN4_MODEL_DIR`), naming `what` on error.
pub fn model_dir(config: &toml::Table, what: &str) -> Result<PathBuf, String> {
    let parsed = Qwen4Config::parse(config).map_err(|e| format!("{what}: {}", e.message))?;
    parsed
        .paths()
        .map(|paths| paths.model_dir)
        .map_err(|e| format!("{what}: {}", e.message))
}

fn parse_slots(value: &toml::Value) -> Result<Vec<SlotClass>, PlanError> {
    let fail = |message: String| PlanError { message };
    let arr = value.as_array().ok_or_else(|| {
        fail(format!(
            "`{SLOTS_KEY}` in the config of `{KIND}` must be an array of `{{ count, capacity }}` tables; got {value}"
        ))
    })?;
    if arr.is_empty() {
        return Err(fail(format!(
            "`{SLOTS_KEY}` in the config of `{KIND}` must list at least one slot class"
        )));
    }
    let mut classes = Vec::with_capacity(arr.len());
    for (idx, item) in arr.iter().enumerate() {
        let table = item.as_table().ok_or_else(|| {
            fail(format!(
                "`{SLOTS_KEY}[{idx}]` in the config of `{KIND}` must be a table `{{ count, capacity }}`; got {item}"
            ))
        })?;
        for key in table.keys() {
            if !matches!(key.as_str(), "count" | "capacity") {
                return Err(fail(format!(
                    "`{SLOTS_KEY}[{idx}]` in the config of `{KIND}` has unknown key `{key}`; use `count` and `capacity`"
                )));
            }
        }
        let u32_key = |key: &str| -> Result<u32, PlanError> {
            let v = table.get(key).ok_or_else(|| {
                fail(format!(
                    "`{SLOTS_KEY}[{idx}]` in the config of `{KIND}` is missing `{key}`"
                ))
            })?;
            v.as_integer()
                .and_then(|n| u32::try_from(n).ok())
                .filter(|&n| n > 0)
                .ok_or_else(|| {
                    fail(format!(
                        "`{SLOTS_KEY}[{idx}].{key}` in the config of `{KIND}` must be a positive u32; got {v}"
                    ))
                })
        };
        classes.push(SlotClass {
            count: u32_key("count")?,
            capacity: u32_key("capacity")?,
        });
    }
    Ok(classes)
}

/// Plan `Limits` for `mk-qwen4-gfx1151` without opening a GPU or loading weights (spec 2.4).
pub fn plan(config: &toml::Table, devices: &[GroupDevice]) -> Result<Limits, PlanError> {
    check_devices(devices)?;
    let parsed = Qwen4Config::parse(config)?;
    check_planned_weights(parsed.weights_bytes, parsed.head).map_err(|e| PlanError { message: e.message })?;
    let paths = parsed.paths()?;
    paths.validate().map_err(|e| PlanError {
        message: e.message().to_owned(),
    })?;
    nagaya_mk_qwen4_gfx1151::plan_with_mtp(parsed.weights_bytes, &parsed.slots, parsed.mtp, parsed.head, parsed.kv)
        .map_err(|message| PlanError { message })
}

/// Factory for `mk-qwen4-gfx1151`.
pub struct Qwen4Factory;

impl Factory for Qwen4Factory {
    fn plan(&self, config: &toml::Table, devices: &[GroupDevice]) -> Result<Limits, PlanError> {
        plan(config, devices)
    }

    fn open(&self, config: &toml::Table, devices: &[GroupDevice]) -> Result<Box<dyn Engine>, OpenError> {
        check_devices(devices).map_err(|e| OpenError {
            kind: OpenErrorKind::Other,
            message: e.message,
        })?;
        let parsed = Qwen4Config::parse(config).map_err(|e| OpenError {
            kind: OpenErrorKind::Other,
            message: e.message,
        })?;
        check_planned_weights(parsed.weights_bytes, parsed.head)?;
        let paths = parsed.paths().map_err(|e| OpenError {
            kind: OpenErrorKind::Other,
            message: e.message,
        })?;
        let planned = nagaya_mk_qwen4_gfx1151::plan_with_mtp(
            parsed.weights_bytes,
            &parsed.slots,
            parsed.mtp,
            parsed.head,
            parsed.kv,
        )
        .map_err(|message| OpenError {
            kind: OpenErrorKind::Other,
            message,
        })?;
        let engine = nagaya_mk_qwen4_gfx1151::open_with_mtp(
            &paths,
            &parsed.slots,
            parsed.mtp,
            nagaya_mk_qwen4_gfx1151::CanaryCheck::Record,
        )
        .map_err(open_error)?;
        log_load_canary(&engine);
        weights_problem(&planned, &engine.limits())?;
        let (identity, _) = nagaya_mk_qwen4_gfx1151::describe_with_mtp(
            &paths,
            &parsed.slots,
            parsed.mtp,
            nagaya_mk_qwen4_gfx1151::CanaryCheck::Record,
        )
        .map_err(open_error)?;
        if identity != engine.identity() {
            return Err(OpenError {
                kind: OpenErrorKind::Other,
                message: "the opened Qwen4 engine has another identity than its description; \
                          the checkpoint or knobs changed after start, so restart the process"
                    .to_owned(),
            });
        }
        Ok(Box::new(engine))
    }

    fn open_problem(&self, config: &toml::Table, devices: &[GroupDevice], freed_bytes: u64) -> Option<String> {
        if let Err(e) = check_devices(devices) {
            return Some(e.message);
        }
        let parsed = match Qwen4Config::parse(config) {
            Ok(p) => p,
            Err(e) => return Some(e.message),
        };
        if let Err(e) = check_planned_weights(parsed.weights_bytes, parsed.head) {
            return Some(e.message);
        }
        let paths = match parsed.paths() {
            Ok(p) => p,
            Err(e) => return Some(e.message),
        };
        nagaya_mk_qwen4_gfx1151::open_problem_with_mtp(&paths, &parsed.slots, freed_bytes, parsed.mtp)
    }

    fn served_names(&self, _engine: &str, config: &toml::Table) -> Option<Vec<String>> {
        let parsed = Qwen4Config::parse(config).ok()?;
        let paths = parsed.paths().ok()?;
        Some(vec![nagaya_mk_qwen4_gfx1151::spec::model_name_from_dir(
            &paths.model_dir,
        )])
    }

    fn describe(&self, config: &toml::Table, devices: &[GroupDevice]) -> Result<Option<(Identity, Limits)>, PlanError> {
        check_devices(devices)?;
        let parsed = Qwen4Config::parse(config)?;
        check_planned_weights(parsed.weights_bytes, parsed.head).map_err(|e| PlanError { message: e.message })?;
        let paths = parsed.paths()?;
        let planned = nagaya_mk_qwen4_gfx1151::plan_with_mtp(
            parsed.weights_bytes,
            &parsed.slots,
            parsed.mtp,
            parsed.head,
            parsed.kv,
        )
        .map_err(|message| PlanError { message })?;
        let (identity, limits) = nagaya_mk_qwen4_gfx1151::describe_with_mtp(
            &paths,
            &parsed.slots,
            parsed.mtp,
            nagaya_mk_qwen4_gfx1151::CanaryCheck::Record,
        )
        .map_err(|e| PlanError {
            message: e.message().to_owned(),
        })?;
        weights_problem(&planned, &limits).map_err(|e| PlanError { message: e.message })?;
        Ok(Some((identity, limits)))
    }
}

struct StoreObjects {
    reader: crate::serving::ObjectReader,
}

impl nagaya_family_qwen4::Objects for StoreObjects {
    fn bytes(&self, id: &str) -> Option<Vec<u8>> {
        let content_id = nagaya_store::ContentId::from_hex(id.strip_prefix("blake3:")?).ok()?;
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("system clock before unix epoch")
            .as_millis() as u64;
        let found = match self
            .reader
            .lock()
            .expect("object store lock poisoned")
            .get(&content_id, now)
        {
            Ok(found) => found?,
            Err(error) => {
                tracing::warn!("cannot read object {}: {error}", content_id.hex());
                return None;
            }
        };
        std::fs::read(&found.path).ok()
    }
}

/// Open the `qwen4` family library from `[engines.family].model_dir` or `QWEN4_MODEL_DIR`.
pub fn open_family(identity: &Identity, table: &toml::Table) -> Result<OpenedFamily, String> {
    open_family_with(identity, table, None)
}

/// Open the `qwen4` family library with an optional object store reader for image parts.
pub fn open_family_with(
    identity: &Identity,
    table: &toml::Table,
    objects: Option<&crate::serving::ObjectReader>,
) -> Result<OpenedFamily, String> {
    let _ = identity;
    for key in table.keys() {
        if key != MODEL_DIR_KEY {
            return Err(format!(
                "the table `[engines.family]` for `qwen4` has unknown key `{key}`; the only allowed key is `{MODEL_DIR_KEY}`"
            ));
        }
    }
    let dir = match table.get(MODEL_DIR_KEY) {
        Some(value) => {
            let text = value
                .as_str()
                .ok_or_else(|| format!("`{MODEL_DIR_KEY}` in `[engines.family]` must be a string path"))?;
            if text.is_empty() {
                return Err(format!("`{MODEL_DIR_KEY}` in `[engines.family]` must not be empty"));
            }
            PathBuf::from(text)
        }
        None => {
            Qwen4Paths::from_env()
                .map_err(|e| {
                    format!(
                        "{}; set `[engines.family].{MODEL_DIR_KEY}` or export `QWEN4_MODEL_DIR`",
                        e.message()
                    )
                })?
                .model_dir
        }
    };
    let tokenizer = nagaya_family_qwen4::Tokenizer::from_dir(&dir)
        .map_err(|e| format!("cannot load Qwen4 tokenizer from `{}`: {e}", dir.display()))?;
    let hash = tokenizer.hash().to_owned();
    let mut family = nagaya_family_qwen4::Qwen4Family::new(tokenizer)
        .map_err(|e| format!("cannot build Qwen4 family from `{}`: {e}", dir.display()))?;
    if let Some(objects) = objects {
        family = family.with_objects(Arc::new(StoreObjects {
            reader: Arc::clone(objects),
        }));
    }
    Ok(OpenedFamily {
        family: Arc::new(family),
        tokenizer_hash: Some(hash),
        speech: None,
        served: ServedName::Identity,
    })
}

fn check_planned_weights(configured: u64, head: HeadFormat) -> Result<(), OpenError> {
    let expected = nagaya_mk_qwen4_gfx1151::planned_arena_bytes(head);
    if configured == expected {
        return Ok(());
    }
    Err(OpenError {
        kind: OpenErrorKind::PartSize,
        message: format!(
            "the weight arena of the Qwen4 engine is {expected} bytes, and the profile plans {configured} bytes; \
             set `{WEIGHTS_KEY} = {expected}` in the config of the engine (or omit `{WEIGHTS_KEY}`)"
        ),
    })
}

fn check_devices(devices: &[GroupDevice]) -> Result<(), PlanError> {
    if devices.len() != 1 {
        return Err(PlanError {
            message: format!(
                "the Qwen4 engine runs on exactly one device, but its profile names {}: name one device in `devices`",
                devices.len()
            ),
        });
    }
    if devices[0].id != 0 {
        return Err(PlanError {
            message: format!(
                "the Qwen4 engine targets HIP device 0, but its profile names device {}; set `devices = [0]`",
                devices[0].id
            ),
        });
    }
    Ok(())
}

fn log_load_canary(engine: &nagaya_mk_qwen4_gfx1151::Qwen4Engine) {
    let report = engine.load_canary();
    let identity = engine.identity();
    let fact = |key: &str| identity.build.get(key).map_or("", String::as_str);
    tracing::info!(
        canary_hash = %nagaya_mk_qwen4_gfx1151::canary::hex(&report.canary_hash),
        canary_ms = report.total_ms.round() as u64,
        engine_build_sha256 = fact("engine_build_sha256"),
        engine_compiler = fact("engine_compiler"),
        engine_hip = fact("engine_hip"),
        "the Qwen4 engine passed its canary at load"
    );
}

pub fn open_error(error: Qwen4Error) -> OpenError {
    let kind = match error.kind() {
        Qwen4ErrorKind::Canary => OpenErrorKind::Canary,
        Qwen4ErrorKind::Other => OpenErrorKind::Other,
    };
    OpenError {
        kind,
        message: error.message().to_owned(),
    }
}

pub fn weights_problem(planned: &Limits, opened: &Limits) -> Result<(), OpenError> {
    let weights = |limits: &Limits| {
        limits
            .memory
            .mandatory
            .iter()
            .find(|term| term.name == "weights")
            .map(|term| term.bytes)
    };
    let (Some(planned), Some(opened)) = (weights(planned), weights(opened)) else {
        return Err(OpenError {
            kind: OpenErrorKind::Other,
            message: "the limits table of the Qwen4 engine has no weights term; \
                      build the engine and the process from one source"
                .to_owned(),
        });
    };
    if planned == opened {
        return Ok(());
    }
    Err(OpenError {
        kind: OpenErrorKind::PartSize,
        message: format!(
            "the weight arena of the Qwen4 engine is {opened} bytes, and the profile plans {planned} bytes; \
             set `{WEIGHTS_KEY} = {opened}` in the config of the engine (or omit `{WEIGHTS_KEY}`)"
        ),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn weights_term(limits: &Limits) -> u64 {
        limits
            .memory
            .mandatory
            .iter()
            .find(|t| t.name == "weights")
            .unwrap()
            .bytes
    }

    fn mtp_term(limits: &Limits) -> u64 {
        limits.memory.mandatory.iter().find(|t| t.name == "mtp").unwrap().bytes
    }

    #[test]
    fn planning_follows_the_head_format_of_qwen4_head8() {
        let config: toml::Table = toml::from_str("mtp = true").unwrap();
        let bf16 = Qwen4Config::parse_with(&config, HeadFormat::Bf16, KvFormat::F32).unwrap();
        let int8 = Qwen4Config::parse_with(&config, HeadFormat::Int8G128, KvFormat::F32).unwrap();
        assert_eq!(bf16.head, HeadFormat::Bf16);
        assert_eq!(int8.head, HeadFormat::Int8G128);
        // The default weight arena is the one the engine loads for that head: 1017 MB BF16 against 516.5 MB int8.
        assert_eq!(
            bf16.weights_bytes,
            nagaya_mk_qwen4_gfx1151::planned_arena_bytes(HeadFormat::Bf16)
        );
        assert_eq!(
            int8.weights_bytes,
            nagaya_mk_qwen4_gfx1151::planned_arena_bytes(HeadFormat::Int8G128)
        );
        assert!(bf16.weights_bytes - int8.weights_bytes > 500_000_000);

        assert!(check_planned_weights(int8.weights_bytes, HeadFormat::Int8G128).is_ok());
        assert!(check_planned_weights(bf16.weights_bytes, HeadFormat::Bf16).is_ok());
        let wrong = check_planned_weights(bf16.weights_bytes, HeadFormat::Int8G128).unwrap_err();
        assert_eq!(wrong.kind, OpenErrorKind::PartSize);

        // With the int8 head, MTP drafts share it: the "mtp" term has no draft head of its own.
        let plan = |c: &Qwen4Config| {
            nagaya_mk_qwen4_gfx1151::plan_with_mtp(c.weights_bytes, &c.slots, c.mtp, c.head, c.kv).unwrap()
        };
        let (lb, li) = (plan(&bf16), plan(&int8));
        assert_eq!(weights_term(&li), int8.weights_bytes);
        assert_eq!(weights_term(&lb), bf16.weights_bytes);
        assert_eq!(
            mtp_term(&lb) - mtp_term(&li),
            nagaya_mk_qwen4_gfx1151::planned_mtp_arena_bytes(HeadFormat::Bf16)
                - nagaya_mk_qwen4_gfx1151::planned_mtp_arena_bytes(HeadFormat::Int8G128)
        );
    }

    fn context_term(limits: &Limits) -> u64 {
        limits
            .memory
            .mandatory
            .iter()
            .find(|t| t.name == "context")
            .unwrap()
            .bytes
    }

    #[test]
    fn planning_follows_the_kv_format_of_qwen4_kv_f16() {
        let config: toml::Table = toml::from_str("mtp = true").unwrap();
        let f32_kv = Qwen4Config::parse_with(&config, HeadFormat::Int8G128, KvFormat::F32).unwrap();
        let f16_kv = Qwen4Config::parse_with(&config, HeadFormat::Int8G128, KvFormat::F16).unwrap();
        assert_eq!(f32_kv.kv, KvFormat::F32);
        assert_eq!(f16_kv.kv, KvFormat::F16);
        // The weights do not depend on the KV format.
        assert_eq!(f32_kv.weights_bytes, f16_kv.weights_bytes);
        let plan = |c: &Qwen4Config| {
            nagaya_mk_qwen4_gfx1151::plan_with_mtp(c.weights_bytes, &c.slots, c.mtp, c.head, c.kv).unwrap()
        };
        let (l32, l16) = (plan(&f32_kv), plan(&f16_kv));
        // The default pool holds 589,824 tokens; f16 cells save 20,480 bytes for each, 11.25 GiB in all. The MTP
        // drafter keeps f32 cells, so its term does not change.
        assert_eq!(context_term(&l32) - context_term(&l16), 589_824 * 20_480);
        assert_eq!(mtp_term(&l32), mtp_term(&l16));
        assert_eq!(weights_term(&l32), weights_term(&l16));
        assert_eq!(l32.parts[3].dtype, nagaya_abi::Dtype::F32);
        assert_eq!(l16.parts[3].dtype, nagaya_abi::Dtype::F16);
    }
}
