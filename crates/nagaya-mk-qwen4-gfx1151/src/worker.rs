//! The single worker thread that owns the HIP device and makes every Qwen4 engine call (spec 3.2, 3.3).

use std::collections::HashMap;
use std::ffi::c_void;
use std::fmt;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, mpsc};

use nagaya_abi::{ControlItem, DraftError, DraftOut, Identity, Limits};

use crate::arena::{self, Arena, PleMmap};
use crate::binding::{self, Binding, PassStop, Qwen4Segment};
use crate::canary;
use crate::context::Qwen4Context;
use crate::control::{SegmentShape, TapSet};
use crate::cuts::{ControlTable, Cuts};
use crate::gpu_host::{self, Host, LaunchKnobs, PassIn};
use crate::media::{self, DeviceRowSlice, HeldRows, ImageUse, LatentOverride};
use crate::mtp::MtpSlotState;
use crate::pass::{Knobs, MtpWeights, Weights};
use crate::safetensors::ShardedSafetensors;
use crate::spec::{self, KvFormat, SlotClass};
use crate::vision::{VisionWeights, VisionWorkspace};

/// Failure kind of `Qwen4Error` (spec 10.4).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Qwen4ErrorKind {
    /// Any failure that a restart might resolve.
    Other,
    /// Canary hash mismatch or missing record (spec 8.1); restart will not change it.
    Canary,
}

/// An error from the Qwen4 engine binding.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Qwen4Error {
    message: String,
    kind: Qwen4ErrorKind,
}

impl Qwen4Error {
    pub fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            kind: Qwen4ErrorKind::Other,
        }
    }

    pub fn canary(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            kind: Qwen4ErrorKind::Canary,
        }
    }

    pub fn message(&self) -> &str {
        &self.message
    }

    pub fn kind(&self) -> Qwen4ErrorKind {
        self.kind
    }
}

impl fmt::Display for Qwen4Error {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.message)
    }
}

impl std::error::Error for Qwen4Error {}

impl From<String> for Qwen4Error {
    fn from(message: String) -> Self {
        Self::new(message)
    }
}

/// Location of a sharded `Qwen/Qwen4-35B-A3B-FP8` safetensors model directory (`QWEN4_MODEL_DIR`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Qwen4Paths {
    pub model_dir: PathBuf,
}

impl Qwen4Paths {
    /// Read the model directory from `QWEN4_MODEL_DIR`.
    pub fn from_env() -> Result<Self, Qwen4Error> {
        let dir = std::env::var_os("QWEN4_MODEL_DIR").ok_or_else(|| {
            Qwen4Error::new("QWEN4_MODEL_DIR is not set; point it at a Qwen4-35B-A3B-FP8 safetensors directory")
        })?;
        if dir.is_empty() {
            return Err(Qwen4Error::new(
                "QWEN4_MODEL_DIR is empty; point it at a Qwen4-35B-A3B-FP8 safetensors directory",
            ));
        }
        Ok(Self {
            model_dir: PathBuf::from(dir),
        })
    }

    /// Construct from an explicit model directory path.
    pub fn from_dir(model_dir: impl Into<PathBuf>) -> Self {
        Self {
            model_dir: model_dir.into(),
        }
    }

    /// Validate that the model directory exists, `config.json` matches Qwen4-35B-A3B-FP8,
    /// `model.safetensors.index.json` and shard headers open cleanly, and tokenizer files exist.
    pub fn validate(&self) -> Result<(spec::ModelConfig, usize), Qwen4Error> {
        if !self.model_dir.is_dir() {
            return Err(Qwen4Error::new(format!(
                "QWEN4_MODEL_DIR {} is not a directory",
                self.model_dir.display()
            )));
        }
        let cfg_path = self.model_dir.join("config.json");
        let cfg_bytes =
            std::fs::read(&cfg_path).map_err(|e| Qwen4Error::new(format!("read {}: {e}", cfg_path.display())))?;
        let cfg = spec::ModelConfig::from_json(&cfg_bytes).map_err(Qwen4Error::new)?;
        if cfg.fp8_block_size != Some([128, 128]) {
            return Err(Qwen4Error::new(format!(
                "expected FP8 [128, 128] checkpoint in {}, got {:?}",
                self.model_dir.display(),
                cfg.fp8_block_size
            )));
        }
        let st = ShardedSafetensors::open_dir(&self.model_dir).map_err(|e| Qwen4Error::new(e.to_string()))?;
        let shard_count = st.shard_paths().len();
        for req in ["tiktoken.model", "tokenizer_config.json"] {
            let p = self.model_dir.join(req);
            if !p.is_file() {
                return Err(Qwen4Error::new(format!(
                    "required tokenizer file {} is missing",
                    p.display()
                )));
            }
        }
        Ok((cfg, shard_count))
    }
}

/// Facts learned from the opened engine.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Spec {
    pub identity: Identity,
    pub limits: Limits,
    pub pass_scratch: u64,
    pub canary_key: canary::Key,
}

const POISONED: &str = "the context is poisoned; free it";

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Call {
    Ok,
    Refused(String),
    Failed(String),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct PassProblem {
    pub message: String,
    pub poison: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct PassRequest {
    pub contexts: Vec<u64>,
    pub lens: Vec<u32>,
    pub tokens: Vec<i32>,
    pub want_logits: bool,
    pub all_logit_rows: bool,
    pub wants: Vec<bool>,
    pub control: Vec<Vec<ControlItem>>,
    pub taps: TapSet,
    pub latent_rows: Vec<LatentOverride>,
    pub images: Vec<ImageUse>,
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct PassReply {
    pub ms: f64,
    pub logits: Option<Vec<u8>>,
    pub taps: Vec<(&'static str, Vec<u8>)>,
}

struct Reload {
    paths: Qwen4Paths,
    digest: String,
    arena_bytes: u64,
}

struct Context {
    ptr: *mut c_void,
    capacity: u32,
    restored_kv: u32,
    restored_idx: u32,
    restored_ple: bool,
    restored_mrope: u32,
    restored_mrope_cursor: bool,
    mtp: Option<MtpSlotState>,
}

/// Device and host memory readings observed while creating one slot class.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ClassReading {
    pub class: SlotClass,
    pub declared: u64,
    pub device: u64,
    pub available_before: Option<u64>,
    pub available_after: Option<u64>,
}

#[derive(Clone, Debug)]
pub struct Pool {
    pub ids: Vec<u64>,
    pub readings: Vec<ClassReading>,
}

struct ThreadState {
    binding: Binding,
    engine: *mut c_void,
    ple: Option<PleMmap>,
    _arena: Option<Arena>,
    weights: Option<Weights>,
    _mtp_arena: Option<Arena>,
    mtp_weights: Option<MtpWeights>,
    mtp: bool,
    _vision_arena: Option<Arena>,
    vision_weights: Option<VisionWeights>,
    vision_ws: Option<VisionWorkspace>,
    held_rows: HeldRows,
    host: Option<Host>,
    contexts: HashMap<u64, Context>,
    next_id: u64,
    fast_mm: bool,
    /// `lm_head` storage, from `QWEN4_HEAD8` at open; reloads keep it.
    head: arena::HeadFormat,
    /// Storage of the K and V cells of every context, from `QWEN4_KV_F16` at open; a pass refuses when the variable
    /// changes after open.
    kv: KvFormat,
    reload: Option<Reload>,
    load_canary: Option<Result<canary::Report, String>>,
}

enum Command {
    Open {
        classes: Vec<SlotClass>,
        reply: mpsc::Sender<Result<Pool, String>>,
    },
    Free {
        ids: Vec<u64>,
        reply: mpsc::Sender<()>,
    },
    N {
        id: u64,
        reply: mpsc::Sender<Result<u32, String>>,
    },
    Max {
        id: u64,
        reply: mpsc::Sender<Result<u32, String>>,
    },
    OwnsKv {
        id: u64,
        reply: mpsc::Sender<Result<bool, String>>,
    },
    Poisoned {
        id: u64,
        reply: mpsc::Sender<Result<bool, String>>,
    },
    Read {
        id: u64,
        part: u32,
        len: usize,
        reply: mpsc::Sender<Result<Vec<u8>, Call>>,
    },
    Write {
        id: u64,
        part: u32,
        bytes: Vec<u8>,
        reply: mpsc::Sender<Call>,
    },
    CellsWrite {
        id: u64,
        part: u32,
        n: u32,
        bytes: Vec<u8>,
        reply: mpsc::Sender<Call>,
    },
    SetN {
        id: u64,
        n: u32,
        reply: mpsc::Sender<Call>,
    },
    Seal {
        id: u64,
        reply: mpsc::Sender<Call>,
    },
    Clear {
        id: u64,
        reply: mpsc::Sender<Call>,
    },
    Pass {
        request: PassRequest,
        reply: mpsc::Sender<Result<PassReply, PassProblem>>,
    },
    PartBytes {
        part: u32,
        n: u32,
        reply: mpsc::Sender<u64>,
    },
    ControlWrite {
        index: u32,
        bytes: Vec<u8>,
        reply: mpsc::Sender<Result<(), String>>,
    },
    Load {
        reply: mpsc::Sender<Result<(), String>>,
    },
    Unload {
        reply: mpsc::Sender<Result<(), String>>,
    },
    LoadCanary {
        reply: mpsc::Sender<Result<canary::Report, String>>,
    },
    Canary {
        reply: mpsc::Sender<Result<canary::Report, String>>,
    },
    Draft {
        id: u64,
        anchor: u32,
        reply: mpsc::Sender<Result<DraftOut, DraftError>>,
    },
    Rewind {
        id: u64,
        to: u32,
        reply: mpsc::Sender<Call>,
    },
    EncodeImage {
        grid_h: u32,
        grid_w: u32,
        patches: Vec<f32>,
        reply: mpsc::Sender<Result<Vec<f32>, String>>,
    },
}

pub(crate) struct Worker {
    sender: Mutex<mpsc::Sender<Command>>,
    spec: Spec,
    paths: Qwen4Paths,
    classes: Vec<SlotClass>,
    mtp: bool,
    kv: KvFormat,
    handles: Mutex<usize>,
}

impl Worker {
    pub fn spec(&self) -> &Spec {
        &self.spec
    }

    pub fn paths(&self) -> &Qwen4Paths {
        &self.paths
    }

    pub fn classes(&self) -> &[SlotClass] {
        &self.classes
    }

    pub fn mtp(&self) -> bool {
        self.mtp
    }

    /// Storage of the K and V cells of the contexts of this engine (`QWEN4_KV_F16` at open).
    pub fn kv(&self) -> KvFormat {
        self.kv
    }

    fn ask<T>(&self, make: impl FnOnce(mpsc::Sender<T>) -> Command) -> Option<T> {
        let (reply, answer) = mpsc::channel();
        let sender = self.sender.lock().ok()?;
        sender.send(make(reply)).ok()?;
        drop(sender);
        answer.recv().ok()
    }

    pub fn acquire(&self) -> Result<(), Qwen4Error> {
        let mut handles = self.handles.lock().expect("engine handles lock poisoned");
        if *handles == 0 {
            self.ask(|reply| Command::Load { reply })
                .unwrap_or_else(|| Err("the Qwen4 engine worker stopped; restart the process".to_owned()))
                .map_err(Qwen4Error::from)?;
        }
        *handles += 1;
        Ok(())
    }

    pub fn acquire_checked(&self, check: canary::CanaryCheck) -> Result<canary::Report, Qwen4Error> {
        self.acquire()?;
        let run = self
            .ask(|reply| Command::LoadCanary { reply })
            .unwrap_or_else(|| Err("the Qwen4 engine worker stopped; restart the process".to_owned()));
        match canary::verify(check, &self.spec.canary_key, &run) {
            Ok(()) => Ok(run.expect("a verified canary has a report")),
            Err(error) => {
                self.release();
                Err(error)
            }
        }
    }

    pub fn release(&self) {
        let Ok(mut handles) = self.handles.lock() else {
            eprintln!("qwen4 engine: handles lock poisoned during release");
            return;
        };
        let Some(next) = handles.checked_sub(1) else {
            eprintln!("qwen4 engine: release called with 0 active handles");
            return;
        };
        *handles = next;
        if *handles == 0
            && let Some(Err(error)) = self.ask(|reply| Command::Unload { reply })
        {
            eprintln!("qwen4 engine: could not free weights during release: {error}");
        }
    }

    pub fn open_states(&self, classes: &[SlotClass]) -> Result<Pool, Qwen4Error> {
        let classes = classes.to_vec();
        self.ask(|reply| Command::Open { classes, reply })
            .unwrap_or_else(|| Err("the Qwen4 engine worker stopped; restart the process".to_owned()))
            .map_err(Qwen4Error::from)
    }

    pub fn free_states(&self, ids: Vec<u64>) {
        if ids.is_empty() {
            return;
        }
        let _ = self.ask(|reply| Command::Free { ids, reply });
    }

    pub fn n(&self, id: u64) -> Result<u32, Qwen4Error> {
        self.ask(|reply| Command::N { id, reply })
            .unwrap_or_else(|| Err("the Qwen4 engine worker stopped; restart the process".to_owned()))
            .map_err(Qwen4Error::from)
    }

    pub fn max(&self, id: u64) -> Result<u32, Qwen4Error> {
        self.ask(|reply| Command::Max { id, reply })
            .unwrap_or_else(|| Err("the Qwen4 engine worker stopped; restart the process".to_owned()))
            .map_err(Qwen4Error::from)
    }

    pub fn owns_kv(&self, id: u64) -> Result<bool, Qwen4Error> {
        self.ask(|reply| Command::OwnsKv { id, reply })
            .unwrap_or_else(|| Err("the Qwen4 engine worker stopped; restart the process".to_owned()))
            .map_err(Qwen4Error::from)
    }

    pub fn poisoned(&self, id: u64) -> Result<bool, Qwen4Error> {
        self.ask(|reply| Command::Poisoned { id, reply })
            .unwrap_or_else(|| Err("the Qwen4 engine worker stopped; restart the process".to_owned()))
            .map_err(Qwen4Error::from)
    }

    pub fn read(&self, id: u64, part: usize, len: usize) -> Result<Vec<u8>, Call> {
        let part = part_id(part)?;
        self.ask(|reply| Command::Read { id, part, len, reply })
            .unwrap_or_else(|| {
                Err(Call::Failed(
                    "the Qwen4 engine worker stopped; restart the process".to_owned(),
                ))
            })
    }

    pub fn write(&self, id: u64, part: usize, bytes: Vec<u8>) -> Call {
        let part = match part_id(part) {
            Ok(part) => part,
            Err(call) => return call,
        };
        self.ask(|reply| Command::Write { id, part, bytes, reply })
            .unwrap_or_else(|| Call::Failed("the Qwen4 engine worker stopped; restart the process".to_owned()))
    }

    pub fn cells_write(&self, id: u64, part: usize, n: u32, bytes: Vec<u8>) -> Call {
        let part = match part_id(part) {
            Ok(part) => part,
            Err(call) => return call,
        };
        self.ask(|reply| Command::CellsWrite {
            id,
            part,
            n,
            bytes,
            reply,
        })
        .unwrap_or_else(|| Call::Failed("the Qwen4 engine worker stopped; restart the process".to_owned()))
    }

    pub fn set_n(&self, id: u64, n: u32) -> Call {
        self.ask(|reply| Command::SetN { id, n, reply })
            .unwrap_or_else(|| Call::Failed("the Qwen4 engine worker stopped; restart the process".to_owned()))
    }

    pub fn seal(&self, id: u64) -> Call {
        self.ask(|reply| Command::Seal { id, reply })
            .unwrap_or_else(|| Call::Failed("the Qwen4 engine worker stopped; restart the process".to_owned()))
    }

    pub fn clear(&self, id: u64) -> Call {
        self.ask(|reply| Command::Clear { id, reply })
            .unwrap_or_else(|| Call::Failed("the Qwen4 engine worker stopped; restart the process".to_owned()))
    }

    pub fn pass(&self, request: PassRequest) -> Result<PassReply, PassProblem> {
        self.ask(|reply| Command::Pass { request, reply }).unwrap_or_else(|| {
            Err(PassProblem {
                message: "the Qwen4 engine worker stopped; restart the process".to_owned(),
                poison: false,
            })
        })
    }

    pub fn canary(&self) -> Result<canary::Report, Qwen4Error> {
        self.ask(|reply| Command::Canary { reply })
            .unwrap_or_else(|| Err("the Qwen4 engine worker stopped; restart the process".to_owned()))
            .map_err(Qwen4Error::from)
    }

    pub fn part_bytes(&self, part: u32, n: u32) -> Option<u64> {
        self.ask(|reply| Command::PartBytes { part, n, reply })
    }

    pub fn control_write(&self, index: u32, bytes: Vec<u8>) -> Result<(), String> {
        self.ask(|reply| Command::ControlWrite { index, bytes, reply })
            .unwrap_or_else(|| Err("the Qwen4 engine worker stopped; restart the process".to_owned()))
    }

    pub fn draft(&self, id: u64, anchor: u32) -> Result<DraftOut, DraftError> {
        self.ask(|reply| Command::Draft { id, anchor, reply })
            .unwrap_or_else(|| {
                Err(DraftError::Failed(
                    "the Qwen4 engine worker stopped; restart the process".to_owned(),
                ))
            })
    }

    pub fn rewind(&self, id: u64, to: u32) -> Call {
        self.ask(|reply| Command::Rewind { id, to, reply })
            .unwrap_or_else(|| Call::Failed("the Qwen4 engine worker stopped; restart the process".to_owned()))
    }

    pub fn encode_image(&self, grid_h: u32, grid_w: u32, patches: Vec<f32>) -> Result<Vec<f32>, Qwen4Error> {
        self.ask(|reply| Command::EncodeImage {
            grid_h,
            grid_w,
            patches,
            reply,
        })
        .unwrap_or_else(|| Err("the Qwen4 engine worker stopped; restart the process".to_owned()))
        .map_err(Qwen4Error::from)
    }
}

fn part_id(part: usize) -> Result<u32, Call> {
    u32::try_from(part)
        .map_err(|_| Call::Refused(format!("the Qwen4 engine has no part {part}; use a part from 0 to 5")))
}

/// Start the singleton worker thread and load the Qwen4 engine.
pub(crate) fn start(paths: Qwen4Paths, classes: Vec<SlotClass>, mtp: bool) -> Result<Arc<Worker>, Qwen4Error> {
    paths.validate()?;
    let head = head_format()?;
    let kv = kv_format()?;
    let arena_bytes = arena::planned_arena_bytes(head);
    spec::limits_with_mtp(arena_bytes, &classes, mtp, head, kv).map_err(Qwen4Error::new)?;
    let weight_need = arena_bytes + if mtp { arena::planned_mtp_arena_bytes(head) } else { 0 };
    check_memory(weight_need)?;

    let (sender, receiver) = mpsc::channel();
    let (ready, first) = mpsc::channel();
    let thread_paths = paths.clone();
    let thread_classes = classes.clone();
    std::thread::Builder::new()
        .name("qwen4-engine".to_owned())
        .spawn(
            move || match ThreadState::open(&thread_paths, &thread_classes, mtp, kv) {
                Ok((state, spec)) => {
                    if ready.send(Ok(spec)).is_ok() {
                        state.run(receiver);
                    }
                }
                Err(error) => {
                    let _ = ready.send(Err(error));
                }
            },
        )
        .map_err(|error| Qwen4Error::new(format!("start the Qwen4 engine worker: {error}")))?;

    let spec = first
        .recv()
        .map_err(|error| Qwen4Error::new(format!("the Qwen4 engine worker did not answer: {error}")))??;
    Ok(Arc::new(Worker {
        sender: Mutex::new(sender),
        spec,
        paths,
        classes,
        mtp,
        kv,
        handles: Mutex::new(0),
    }))
}

/// Describe `Identity` and `Limits` without opening a GPU or loading weights (spec 11.1).
pub(crate) fn describe(
    paths: &Qwen4Paths,
    classes: &[SlotClass],
    check: canary::CanaryCheck,
    mtp: bool,
) -> Result<(Identity, Limits), Qwen4Error> {
    let (_, shard_count) = paths.validate()?;
    let digest = arena::spot_digest(&paths.model_dir).map_err(Qwen4Error::new)?;
    let fast_mm = fast_mm()?;
    let head = head_format()?;
    let kv = kv_format()?;
    let (_, build) = binding::linked().map_err(Qwen4Error::new)?;
    let text = spec::text_facts(&paths.model_dir).map_err(Qwen4Error::new)?;
    let arena_bytes = arena::planned_arena_bytes(head);
    let key = canary::Key {
        checkpoint: digest.clone(),
        fast_mm,
        head8: head == arena::HeadFormat::Int8G128,
        kv_f16: kv == KvFormat::F16,
    };
    let canary_hash = canary::identity_hash(check, &key)?;
    let limits = spec::limits_with_mtp(arena_bytes, classes, mtp, head, kv).map_err(Qwen4Error::new)?;
    Ok((
        spec::identity_with_mtp(
            &paths.model_dir,
            shard_count,
            &build,
            fast_mm,
            &digest,
            &text,
            &canary_hash,
            mtp,
            head,
            kv,
        ),
        limits,
    ))
}

fn fast_mm() -> Result<bool, Qwen4Error> {
    match std::env::var("QWEN4_FAST_MM") {
        Ok(value) => fast_mm_from(Some(&value)),
        Err(std::env::VarError::NotPresent) => fast_mm_from(None),
        Err(error) => Err(Qwen4Error::new(format!("QWEN4_FAST_MM: {error}"))),
    }
}

/// The `lm_head` storage from `QWEN4_HEAD8` in the environment (`head_format_from`).
pub(crate) fn head_format() -> Result<arena::HeadFormat, Qwen4Error> {
    match std::env::var("QWEN4_HEAD8") {
        Ok(value) => head_format_from(Some(&value)),
        Err(std::env::VarError::NotPresent) => head_format_from(None),
        Err(error) => Err(Qwen4Error::new(format!("QWEN4_HEAD8: {error}"))),
    }
}

/// `QWEN4_HEAD8`: unset or `0` keeps the BF16 `lm_head`; `1` stores it as `int8 g128` (one f16 scale per row and
/// 128 columns; half the bytes per decode step; moves output bits, so it is part of the identity).
fn head_format_from(value: Option<&str>) -> Result<arena::HeadFormat, Qwen4Error> {
    match value {
        Some("0") | None => Ok(arena::HeadFormat::Bf16),
        Some("1") => Ok(arena::HeadFormat::Int8G128),
        Some(other) => Err(Qwen4Error::new(format!("QWEN4_HEAD8={other}: want 0 or 1"))),
    }
}

/// The storage of the K and V cells from `QWEN4_KV_F16` in the environment (`kv_format_from`).
pub(crate) fn kv_format() -> Result<KvFormat, Qwen4Error> {
    match std::env::var("QWEN4_KV_F16") {
        Ok(value) => kv_format_from(Some(&value)),
        Err(std::env::VarError::NotPresent) => kv_format_from(None),
        Err(error) => Err(Qwen4Error::new(format!("QWEN4_KV_F16: {error}"))),
    }
}

/// `QWEN4_KV_F16`: unset or `0` keeps `f32` K and V cells; `1` stores them as `f16`, rounded to nearest even, and a
/// value past the f16 range traps (half the K and V bytes; moves output bits, so it is part of the identity).
fn kv_format_from(value: Option<&str>) -> Result<KvFormat, Qwen4Error> {
    match value {
        Some("0") | None => Ok(KvFormat::F32),
        Some("1") => Ok(KvFormat::F16),
        Some(other) => Err(Qwen4Error::new(format!("QWEN4_KV_F16={other}: want 0 or 1"))),
    }
}

fn fast_mm_from(value: Option<&str>) -> Result<bool, Qwen4Error> {
    match value {
        Some("1") | None => Ok(true),
        Some("0") => Ok(false),
        Some(other) => Err(Qwen4Error::new(format!("QWEN4_FAST_MM={other}: want 0 or 1"))),
    }
}

fn env_text(name: &str) -> Option<String> {
    std::env::var_os(name).map(|value| value.into_string().unwrap_or_else(|_| "<not UTF-8>".to_owned()))
}

fn watchdog_deadline(value: Option<&str>) -> Result<f64, Qwen4Error> {
    let Some(value) = value else {
        return Ok(10.0);
    };
    match value.parse::<f64>() {
        Ok(seconds) if seconds > 0.0 && seconds <= 3600.0 => Ok(seconds),
        _ => Err(Qwen4Error::new(format!(
            "QWEN4_WATCHDOG_DEADLINE_S={value}: want seconds in (0, 3600]"
        ))),
    }
}

/// Host safety floor: keep 12 GiB of MemAvailable free (spec 4.7).
const MEMORY_FLOOR: u64 = 12 << 30;

fn memory_problem(what: &str, available: u64, needed: u64) -> Result<(), String> {
    if available < needed.saturating_add(MEMORY_FLOOR) {
        return Err(format!(
            "{what} takes {needed} bytes in memory, but only {available} bytes are available and the floor is \
             {MEMORY_FLOOR}; free memory or use fewer/smaller slots"
        ));
    }
    Ok(())
}

fn mem_available() -> Result<u64, Qwen4Error> {
    let text =
        std::fs::read_to_string("/proc/meminfo").map_err(|error| Qwen4Error::new(format!("/proc/meminfo: {error}")))?;
    text.lines()
        .find_map(|line| line.strip_prefix("MemAvailable:"))
        .and_then(|rest| rest.split_whitespace().next())
        .and_then(|value| value.parse::<u64>().ok())
        .map(|kilobytes| kilobytes * 1024)
        .ok_or_else(|| Qwen4Error::new("/proc/meminfo has no MemAvailable"))
}

fn check_memory(needed: u64) -> Result<(), Qwen4Error> {
    memory_problem("the Qwen4 weight arena", mem_available()?, needed).map_err(Qwen4Error::new)
}

fn open_memory_problem(needed: u64, available: u64, freed: u64) -> Result<(), String> {
    if available.saturating_add(freed) >= needed.saturating_add(MEMORY_FLOOR) {
        return Ok(());
    }
    Err(format!(
        "the Qwen4 engine needs {needed} bytes in memory, but only {available} bytes are available, the unload frees \
         at most {freed} bytes, and the floor is {MEMORY_FLOOR} bytes; unload other engines or free memory"
    ))
}

/// Memory/checkpoint pre-check before starting an open (spec 3.3b).
pub(crate) fn open_problem(paths: &Qwen4Paths, classes: &[SlotClass], freed: u64, mtp: bool) -> Option<String> {
    if let Err(error) = paths.validate() {
        return Some(error.to_string());
    }
    let head = match head_format() {
        Ok(head) => head,
        Err(error) => return Some(error.to_string()),
    };
    let kv = match kv_format() {
        Ok(kv) => kv,
        Err(error) => return Some(error.to_string()),
    };
    let arena_bytes = arena::planned_arena_bytes(head);
    let limits = match spec::limits_with_mtp(arena_bytes, classes, mtp, head, kv) {
        Ok(l) => l,
        Err(e) => return Some(e),
    };
    let needed: u64 = limits.memory.mandatory.iter().map(|t| t.bytes).sum();
    match mem_available() {
        Ok(available) => open_memory_problem(needed, available, freed).err(),
        Err(error) => Some(error.to_string()),
    }
}

fn taken_bytes(before: u64, after: u64, what: &str) -> Result<u64, String> {
    before.checked_sub(after).ok_or_else(|| {
        format!(
            "the free device memory grew from {before} to {after} bytes while the engine made {what}; \
             stop any other GPU client"
        )
    })
}

fn remake_context(
    old: *mut c_void,
    capacity: u32,
    free: impl Fn(*mut c_void),
    new: impl FnOnce(u32) -> *mut c_void,
    max: impl FnOnce(*mut c_void) -> u32,
) -> Result<*mut c_void, String> {
    free(old);
    let ptr = new(capacity);
    if ptr.is_null() {
        return Err(format!(
            "the Qwen4 engine made no context of {capacity} tokens; the slot has no context now"
        ));
    }
    let made = max(ptr);
    if made != capacity {
        free(ptr);
        return Err(format!(
            "the Qwen4 engine made a context of {made} tokens, not {capacity}; the slot has no context now"
        ));
    }
    Ok(ptr)
}

fn open_contexts(
    count: u32,
    capacity: u32,
    mut new: impl FnMut(u32) -> *mut c_void,
    mut max: impl FnMut(*mut c_void) -> u32,
    mut free: impl FnMut(*mut c_void),
) -> Result<Vec<(*mut c_void, u32)>, String> {
    let mut made: Vec<(*mut c_void, u32)> = Vec::new();
    for _ in 0..count {
        let ptr = new(capacity);
        if ptr.is_null() {
            for (ptr, _) in made.drain(..) {
                free(ptr);
            }
            return Err(format!("the Qwen4 engine made no context of {capacity} tokens"));
        }
        let max_tokens = max(ptr);
        made.push((ptr, max_tokens));
    }
    Ok(made)
}

fn probe_shapes(capacity: u32) -> [(u32, bool); 2] {
    let rest = capacity
        .checked_sub(1)
        .expect("probe context holds at least two tokens");
    [(1, false), (rest, true)]
}

impl ThreadState {
    fn open(paths: &Qwen4Paths, classes: &[SlotClass], mtp: bool, kv: KvFormat) -> Result<(Self, Spec), Qwen4Error> {
        let (_, shard_count) = paths.validate()?;
        let digest = arena::spot_digest(&paths.model_dir).map_err(Qwen4Error::new)?;
        let fast_mm = fast_mm()?;
        let head = head_format()?;
        let (binding, build) = binding::linked().map_err(Qwen4Error::new)?;
        if let Some(problem) = spec::parts_problem(
            kv,
            |part| unsafe { (binding.state_bytes)(part) },
            |part, n| unsafe { (binding.part_bytes)(part, n, kv) },
        ) {
            return Err(Qwen4Error::new(problem));
        }

        let text = spec::text_facts(&paths.model_dir).map_err(Qwen4Error::new)?;
        let (arena, ple, weights, arena_bytes) =
            arena::load(&paths.model_dir, &binding, fast_mm, head).map_err(Qwen4Error::new)?;
        let (vision_arena, vision_weights, _) =
            arena::load_vision(&paths.model_dir, &binding).map_err(Qwen4Error::new)?;
        let vision_ws = unsafe { VisionWorkspace::new(&binding) }.map_err(Qwen4Error::new)?;
        let (mtp_arena, mtp_weights) = if mtp {
            let (ma, mw, _) = arena::load_mtp(&paths.model_dir, &binding, fast_mm, head).map_err(Qwen4Error::new)?;
            (Some(ma), Some(mw))
        } else {
            (None, None)
        };
        let deadline = watchdog_deadline(env_text("QWEN4_WATCHDOG_DEADLINE_S").as_deref())?;
        let engine = unsafe { (binding.engine_open)(deadline) };
        if engine.is_null() {
            unsafe { vision_ws.free(&binding) };
            return Err(Qwen4Error::new("qwen4_engine_open returned no engine"));
        }
        let max_slot_tokens = spec::max_slot_tokens(classes);
        let host = unsafe { Host::new(&binding, max_slot_tokens) };

        let mut state = Self {
            binding,
            engine,
            ple: Some(ple),
            _arena: Some(arena),
            weights: Some(weights),
            _mtp_arena: mtp_arena,
            mtp_weights,
            mtp,
            _vision_arena: Some(vision_arena),
            vision_weights: Some(vision_weights),
            vision_ws: Some(vision_ws),
            held_rows: HeldRows::default(),
            host: Some(host),
            contexts: HashMap::new(),
            next_id: 0,
            fast_mm,
            head,
            kv,
            reload: Some(Reload {
                paths: paths.clone(),
                digest: digest.clone(),
                arena_bytes,
            }),
            load_canary: None,
        };

        let pass_scratch = state.measure_pass_scratch().map_err(Qwen4Error::new)?;
        spec::scratch_problem(max_slot_tokens, pass_scratch).map_err(Qwen4Error::new)?;
        state.make_control_table();
        state.run_load_canary();

        let canary_key = canary::Key {
            checkpoint: digest.clone(),
            fast_mm,
            head8: head == arena::HeadFormat::Int8G128,
            kv_f16: kv == KvFormat::F16,
        };
        let canary_hash = canary::record(&canary_key).unwrap_or_default();
        let identity = spec::identity_with_mtp(
            &paths.model_dir,
            shard_count,
            &build,
            fast_mm,
            &digest,
            &text,
            canary_hash,
            mtp,
            head,
            kv,
        );
        let limits = spec::limits_with_mtp(arena_bytes, classes, mtp, head, kv).map_err(Qwen4Error::new)?;
        Ok((
            state,
            Spec {
                identity,
                limits,
                pass_scratch,
                canary_key,
            },
        ))
    }

    fn load_again(&mut self) -> Result<(), String> {
        if self.weights.is_some() {
            return Ok(());
        }
        let Some(reload) = &self.reload else {
            return Err("this engine has no checkpoint to reload".to_owned());
        };
        reload.paths.validate().map_err(|e| e.to_string())?;
        let need = reload.arena_bytes
            + crate::vision::vision_declared_bytes()
            + if self.mtp {
                arena::planned_mtp_arena_bytes(self.head)
            } else {
                0
            };
        check_memory(need).map_err(|e| e.to_string())?;
        let digest = arena::spot_digest(&reload.paths.model_dir)?;
        if digest != reload.digest {
            return Err(
                "the Qwen4 checkpoint changed since the first load, and the identity names the first one; \
                 restart the process"
                    .to_owned(),
            );
        }
        let (arena, ple, weights, arena_bytes) =
            arena::load(&reload.paths.model_dir, &self.binding, self.fast_mm, self.head)?;
        if arena_bytes != reload.arena_bytes {
            return Err(format!(
                "reloaded arena has {arena_bytes} bytes, first load had {}; restart the process",
                reload.arena_bytes
            ));
        }
        let (vision_arena, vision_weights, _) = arena::load_vision(&reload.paths.model_dir, &self.binding)?;
        let vision_ws = unsafe { VisionWorkspace::new(&self.binding) }?;
        let (mtp_arena, mtp_weights) = if self.mtp {
            let (ma, mw, _) = arena::load_mtp(&reload.paths.model_dir, &self.binding, self.fast_mm, self.head)?;
            (Some(ma), Some(mw))
        } else {
            (None, None)
        };
        self.ple = Some(ple);
        self._arena = Some(arena);
        self.weights = Some(weights);
        self._vision_arena = Some(vision_arena);
        self.vision_weights = Some(vision_weights);
        self.vision_ws = Some(vision_ws);
        self.held_rows.forget();
        self._mtp_arena = mtp_arena;
        self.mtp_weights = mtp_weights;
        self.run_load_canary();
        Ok(())
    }

    fn run_load_canary(&mut self) {
        canary::count_load_run();
        self.load_canary = Some(self.run_canary());
    }

    fn unload(&mut self) -> Result<(), String> {
        if !self.contexts.is_empty() {
            return Err(format!(
                "{} contexts are still open; free them before unloading weights",
                self.contexts.len()
            ));
        }
        if let Some(ws) = self.vision_ws.take() {
            unsafe { ws.free(&self.binding) };
        }
        self.vision_weights = None;
        self._vision_arena = None;
        self.held_rows.forget();
        self.mtp_weights = None;
        self._mtp_arena = None;
        self.weights = None;
        self.ple = None;
        self._arena = None;
        Ok(())
    }

    fn free_device_bytes(&self) -> Result<u64, String> {
        let mut free = 0usize;
        let mut total = 0usize;
        let code = unsafe { (self.binding.mem_get_info)(&mut free, &mut total) };
        if code != 0 {
            return Err(format!("hipMemGetInfo failed with HIP error {code}"));
        }
        Ok(free as u64)
    }

    fn measure_pass_scratch(&mut self) -> Result<u64, String> {
        let before = self.free_device_bytes()?;
        let context = unsafe { (self.binding.ctx_new)(self.engine, spec::PROBE_CAPACITY, self.kv) };
        if context.is_null() {
            return Err(format!(
                "the Qwen4 engine made no context of {} tokens for the pass scratch probe",
                spec::PROBE_CAPACITY
            ));
        }
        let result = self.probe_passes(context);
        unsafe { (self.binding.ctx_free)(self.engine, context) };
        let after = self.free_device_bytes()?;
        result?;
        before
            .checked_sub(after)
            .ok_or_else(|| format!("free device memory grew from {before} to {after} bytes during the scratch probe"))
    }

    fn probe_passes(&mut self, context: *mut c_void) -> Result<(), String> {
        let tokens: Vec<i32> = (1..=spec::PROBE_CAPACITY as i32).collect();
        let mut start = 0;
        for (count, want_logits) in probe_shapes(spec::PROBE_CAPACITY) {
            let end = start + count as usize;
            self.probe_pass(context, &tokens[start..end], want_logits)?;
            start = end;
        }
        Ok(())
    }

    fn probe_pass(&mut self, context: *mut c_void, tokens: &[i32], want_logits: bool) -> Result<(), String> {
        let segments = binding::segments(&[context], &[tokens.len() as u32], tokens);
        let rows = usize::from(want_logits);
        let mut logits = vec![0f32; rows * spec::VOCAB as usize];
        let logits = want_logits.then_some(logits.as_mut_slice());
        match self.run_pass(&segments, logits) {
            Ok(_ms) => Ok(()),
            Err(PassStop::Refused(why)) => Err(format!("the pass scratch probe was refused: {why}")),
            Err(PassStop::Stopped(why)) => Err(format!("the pass scratch probe stopped: {why}")),
        }
    }

    fn run(mut self, receiver: mpsc::Receiver<Command>) {
        for command in receiver {
            self.handle(command);
        }
    }

    fn handle(&mut self, command: Command) {
        match command {
            Command::Open { classes, reply } => {
                let _ = reply.send(self.open_pool(&classes));
            }
            Command::Free { ids, reply } => {
                self.free_ids(&ids);
                let _ = reply.send(());
            }
            Command::N { id, reply } => {
                let _ = reply.send(self.with_context(id, |s, c| unsafe { (s.binding.ctx_n)(c.ptr) }));
            }
            Command::Max { id, reply } => {
                let _ = reply.send(self.with_context(id, |s, c| unsafe { (s.binding.ctx_max)(c.ptr) }));
            }
            Command::OwnsKv { id, reply } => {
                let _ = reply.send(self.with_context(id, |s, c| unsafe { (s.binding.ctx_owns_kv)(c.ptr) }));
            }
            Command::Poisoned { id, reply } => {
                let _ = reply.send(self.with_context(id, |s, c| unsafe { (s.binding.ctx_poisoned)(c.ptr) }));
            }
            Command::Read { id, part, len, reply } => {
                let _ = reply.send(self.read(id, part, len));
            }
            Command::Write { id, part, bytes, reply } => {
                let _ = reply.send(self.write(id, part, &bytes));
            }
            Command::CellsWrite {
                id,
                part,
                n,
                bytes,
                reply,
            } => {
                let _ = reply.send(self.cells_write(id, part, n, &bytes));
            }
            Command::SetN { id, n, reply } => {
                let _ = reply.send(self.set_n(id, n));
            }
            Command::Seal { id, reply } => {
                let _ = reply.send(self.seal(id));
            }
            Command::Clear { id, reply } => {
                let _ = reply.send(self.clear(id));
            }
            Command::Pass { request, reply } => {
                let _ = reply.send(self.pass(request));
            }
            Command::PartBytes { part, n, reply } => {
                let _ = reply.send(unsafe { (self.binding.part_bytes)(part, n, self.kv) });
            }
            Command::ControlWrite { index, bytes, reply } => {
                let _ = reply.send(self.control_write(index, &bytes));
            }
            Command::Load { reply } => {
                let _ = reply.send(self.load_again());
            }
            Command::Unload { reply } => {
                let _ = reply.send(self.unload());
            }
            Command::LoadCanary { reply } => {
                let _ = reply.send(
                    self.load_canary
                        .clone()
                        .unwrap_or_else(|| Err("no load ran a canary; this is a defect of the engine".to_owned())),
                );
            }
            Command::Canary { reply } => {
                let _ = reply.send(self.run_canary());
            }
            Command::Draft { id, anchor, reply } => {
                let _ = reply.send(self.draft(id, anchor));
            }
            Command::Rewind { id, to, reply } => {
                let _ = reply.send(self.rewind(id, to));
            }
            Command::EncodeImage {
                grid_h,
                grid_w,
                patches,
                reply,
            } => {
                let _ = reply.send(self.encode_image(grid_h, grid_w, &patches));
            }
        }
    }

    fn open_pool(&mut self, classes: &[SlotClass]) -> Result<Pool, String> {
        let needed: u64 = classes
            .iter()
            .map(|c| {
                u64::from(c.count)
                    * (spec::context_declared_bytes(c.capacity, self.kv)
                        + if self.mtp {
                            crate::mtp::mtp_slot_bytes(c.capacity)
                        } else {
                            0
                        })
            })
            .sum();
        memory_problem(
            "the Qwen4 context pool",
            mem_available().map_err(|e| e.to_string())?,
            needed,
        )?;
        let mut ids = Vec::new();
        let mut readings = Vec::new();
        for class in classes {
            let free_before = self.free_device_bytes();
            let available_before = mem_available();
            let made = self.open_states(*class);
            let free_after = self.free_device_bytes();
            let available_after = mem_available();
            let made_ids = match made {
                Ok(made) => {
                    ids.extend(&made);
                    made
                }
                Err(error) => {
                    self.free_ids(&ids);
                    return Err(error);
                }
            };
            let taken = match (free_before, free_after) {
                (Ok(before), Ok(after)) => taken_bytes(
                    before,
                    after,
                    &format!("{} contexts of {}", class.count, class.capacity),
                ),
                (Err(error), _) | (_, Err(error)) => Err(error),
            };
            let device = match taken {
                Ok(device) => device,
                Err(error) => {
                    self.free_ids(&ids);
                    return Err(error);
                }
            };
            if let Err(problem) = spec::class_problem(*class, device, self.kv) {
                self.free_ids(&ids);
                return Err(problem);
            }
            if self.mtp {
                for id in made_ids {
                    let cap = self.contexts[&id].capacity;
                    match unsafe { MtpSlotState::new(&self.binding, cap) } {
                        Ok(slot) => {
                            if let Some(ctx) = self.contexts.get_mut(&id) {
                                ctx.mtp = Some(slot);
                            }
                        }
                        Err(error) => {
                            self.free_ids(&ids);
                            return Err(error);
                        }
                    }
                }
            }
            readings.push(ClassReading {
                class: *class,
                declared: u64::from(class.count) * spec::context_declared_bytes(class.capacity, self.kv),
                device,
                available_before: available_before.ok(),
                available_after: available_after.ok(),
            });
        }
        Ok(Pool { ids, readings })
    }

    fn run_canary(&mut self) -> Result<canary::Report, String> {
        if self.weights.is_none() {
            return Err("the canary needs the weights, and they are not loaded; open a handle first".to_owned());
        }
        let capacity = |which: canary::Which| {
            which.tokens_needed().div_ceil(spec::CAPACITY_STEP as usize) as u32 * spec::CAPACITY_STEP
        };
        let classes = [canary::Which::Short, canary::Which::Long].map(|which| SlotClass {
            count: 1,
            capacity: capacity(which),
        });
        let needed: u64 = classes
            .iter()
            .map(|c| spec::context_declared_bytes(c.capacity, self.kv))
            .sum();
        memory_problem(
            "the Qwen4 canary contexts",
            mem_available().map_err(|e| e.to_string())?,
            needed,
        )?;
        let mut ids = Vec::with_capacity(classes.len());
        for class in classes {
            match self.open_states(class) {
                Ok(made) => ids.extend(made),
                Err(error) => {
                    self.free_ids(&ids);
                    return Err(error);
                }
            }
        }
        let result = canary::run(|call| {
            let request = PassRequest {
                contexts: call.contexts.iter().map(|which| ids[*which as usize]).collect(),
                lens: call.lens.clone(),
                tokens: call.tokens.clone(),
                want_logits: true,
                all_logit_rows: false,
                wants: vec![true; call.lens.len()],
                control: vec![Vec::new(); call.lens.len()],
                taps: TapSet::default(),
                latent_rows: Vec::new(),
                images: Vec::new(),
            };
            let reply = self.pass(request).map_err(|problem| {
                format!(
                    "a canary pass failed: {}{}",
                    problem.message,
                    if problem.poison {
                        " (the pass poisoned its contexts)"
                    } else {
                        ""
                    }
                )
            })?;
            let bytes = reply.logits.ok_or_else(|| {
                "a canary pass gave no logits; the engine must give one row for each segment".to_owned()
            })?;
            Ok(bytes
                .as_chunks::<4>()
                .0
                .chunks(spec::VOCAB as usize)
                .map(|row| row.iter().map(|chunk| f32::from_le_bytes(*chunk)).collect())
                .collect())
        });
        self.free_ids(&ids);
        result
    }

    fn free_ids(&mut self, ids: &[u64]) {
        for id in ids {
            if let Some(context) = self.contexts.remove(id) {
                if let Some(mtp) = context.mtp {
                    unsafe { mtp.free(&self.binding) };
                }
                unsafe { (self.binding.ctx_free)(self.engine, context.ptr) };
            }
        }
    }

    fn open_states(&mut self, class: SlotClass) -> Result<Vec<u64>, String> {
        let SlotClass { count, capacity } = class;
        if count == 0 {
            return Err("a handle needs at least one context".to_owned());
        }
        if capacity == 0 || capacity > spec::MAX_CONTEXT || !capacity.is_multiple_of(spec::CAPACITY_STEP) {
            return Err(format!(
                "a context capacity of {capacity} is not a multiple of {} in 1..={}",
                spec::CAPACITY_STEP,
                spec::MAX_CONTEXT
            ));
        }
        let made = open_contexts(
            count,
            capacity,
            |cap| unsafe { (self.binding.ctx_new)(self.engine, cap, self.kv) },
            |ptr| unsafe { (self.binding.ctx_max)(ptr) },
            |ptr| unsafe { (self.binding.ctx_free)(self.engine, ptr) },
        )?;
        let mut ids = Vec::with_capacity(made.len());
        for (ptr, max) in made {
            let id = self.next_id;
            self.next_id += 1;
            self.contexts.insert(
                id,
                Context {
                    ptr,
                    capacity: max,
                    restored_kv: 0,
                    restored_idx: 0,
                    restored_ple: false,
                    restored_mrope: 0,
                    restored_mrope_cursor: false,
                    mtp: None,
                },
            );
            ids.push(id);
        }
        Ok(ids)
    }

    fn with_context<T>(&self, id: u64, call: impl FnOnce(&Self, &Context) -> T) -> Result<T, String> {
        let context = self
            .contexts
            .get(&id)
            .ok_or_else(|| format!("context {id} is not in this engine"))?;
        Ok(call(self, context))
    }

    fn read(&self, id: u64, part: u32, len: usize) -> Result<Vec<u8>, Call> {
        let context = self.context(id)?;
        if unsafe { (self.binding.ctx_poisoned)(context.ptr) } {
            return Err(Call::Refused(POISONED.to_owned()));
        }
        let n = unsafe { (self.binding.ctx_n)(context.ptr) };
        let expected = match part {
            0 => spec::GDN_STATE_BYTES,
            1 => spec::GDN_CONV_BYTES,
            2 => spec::PLE_CONV_BYTES,
            3 => u64::from(n) * self.kv.row_bytes(),
            4 => u64::from(n) * spec::IDX_ROW_BYTES,
            5 => spec::PLE_HIST_BYTES,
            6 => u64::from(n) * spec::MROPE_POS_ROW_BYTES,
            7 => spec::MROPE_CURSOR_BYTES,
            other => {
                return Err(Call::Refused(format!(
                    "the Qwen4 engine has no part {other}; use a part from 0 to 7"
                )));
            }
        };
        if len as u64 != expected {
            return Err(Call::Refused(format!(
                "the buffer is {len} bytes; part {part} holds {expected} bytes at n = {n}"
            )));
        }
        let mut bytes = Aligned::zeroed(len);
        unsafe { (self.binding.state_read)(self.engine, context.ptr, part, bytes.as_mut_ptr()) };
        Ok(bytes.to_vec())
    }

    fn write(&mut self, id: u64, part: u32, bytes: &[u8]) -> Call {
        let context = match self.context(id) {
            Ok(context) => context,
            Err(call) => return call,
        };
        let ptr = context.ptr;
        let poisoned = unsafe { (self.binding.ctx_poisoned)(ptr) };
        let n = unsafe { (self.binding.ctx_n)(ptr) };
        let owns_kv = unsafe { (self.binding.ctx_owns_kv)(ptr) };
        let bytes = Aligned::copy(bytes);
        match part {
            0..=2 => {
                if poisoned {
                    return Call::Refused(POISONED.to_owned());
                }
                let expected = match part {
                    0 => spec::GDN_STATE_BYTES,
                    1 => spec::GDN_CONV_BYTES,
                    _ => spec::PLE_CONV_BYTES,
                };
                if bytes.len() as u64 != expected {
                    return Call::Refused(format!(
                        "part {part} holds {expected} bytes; the write has {}",
                        bytes.len()
                    ));
                }
                unsafe { (self.binding.state_write)(self.engine, ptr, part, bytes.as_ptr()) };
                if unsafe { (self.binding.ctx_poisoned)(ptr) } {
                    return Call::Failed("the write poisoned the context".to_owned());
                }
                if let Some(context) = self.contexts.get_mut(&id)
                    && let Some(mtp) = context.mtp.as_mut()
                {
                    mtp.window = None;
                }
                Call::Ok
            }
            3 | 4 | 6 => Call::Refused(format!("part {part} is cells; use cells_write with the row count")),
            5 => {
                if poisoned {
                    return Call::Refused(POISONED.to_owned());
                }
                if n != 0 || !owns_kv {
                    return Call::Refused(format!(
                        "ple_hist needs an empty context that owns its K/V; this one has {n} tokens and owns_kv={owns_kv}"
                    ));
                }
                if bytes.len() as u64 != spec::PLE_HIST_BYTES {
                    return Call::Refused(format!(
                        "ple_hist holds {} bytes; the write has {}",
                        spec::PLE_HIST_BYTES,
                        bytes.len()
                    ));
                }
                let history = bytes.to_vec();
                let first = i32::from_ne_bytes([history[0], history[1], history[2], history[3]]);
                let second = i32::from_ne_bytes([history[4], history[5], history[6], history[7]]);
                for (index, value) in [first, second].into_iter().enumerate() {
                    if value < 0 || value as u32 >= spec::VOCAB {
                        return Call::Refused(format!(
                            "ple_hist[{index}] = {value} is not a token id in 0..{}",
                            spec::VOCAB
                        ));
                    }
                }
                unsafe { (self.binding.state_write)(self.engine, ptr, part, bytes.as_ptr()) };
                if unsafe { (self.binding.ctx_poisoned)(ptr) } {
                    return Call::Failed("the write poisoned the context".to_owned());
                }
                if let Some(context) = self.contexts.get_mut(&id) {
                    context.restored_ple = true;
                    if let Some(mtp) = context.mtp.as_mut() {
                        mtp.window = None;
                    }
                }
                Call::Ok
            }
            7 => {
                if poisoned {
                    return Call::Refused(POISONED.to_owned());
                }
                if n != 0 || !owns_kv {
                    return Call::Refused(format!(
                        "mrope_cursor needs an empty context that owns its K/V; this one has {n} tokens and owns_kv={owns_kv}"
                    ));
                }
                if bytes.len() as u64 != spec::MROPE_CURSOR_BYTES {
                    return Call::Refused(format!(
                        "mrope_cursor holds {} bytes; the write has {}",
                        spec::MROPE_CURSOR_BYTES,
                        bytes.len()
                    ));
                }
                unsafe { (self.binding.state_write)(self.engine, ptr, part, bytes.as_ptr()) };
                if unsafe { (self.binding.ctx_poisoned)(ptr) } {
                    return Call::Failed("the write poisoned the context".to_owned());
                }
                if let Some(context) = self.contexts.get_mut(&id) {
                    context.restored_mrope_cursor = true;
                    if let Some(mtp) = context.mtp.as_mut() {
                        mtp.window = None;
                    }
                }
                Call::Ok
            }
            other => Call::Refused(format!("the Qwen4 engine has no part {other}; use a part from 0 to 7")),
        }
    }

    fn cells_write(&mut self, id: u64, part: u32, n: u32, bytes: &[u8]) -> Call {
        let context = match self.context(id) {
            Ok(context) => context,
            Err(call) => return call,
        };
        let ptr = context.ptr;
        let capacity = context.capacity;
        let poisoned = unsafe { (self.binding.ctx_poisoned)(ptr) };
        let current = unsafe { (self.binding.ctx_n)(ptr) };
        let owns_kv = unsafe { (self.binding.ctx_owns_kv)(ptr) };
        if poisoned {
            return Call::Refused(POISONED.to_owned());
        }
        let bytes = Aligned::copy(bytes);
        let row = match part {
            3 => self.kv.row_bytes(),
            4 => spec::IDX_ROW_BYTES,
            6 => spec::MROPE_POS_ROW_BYTES,
            other => {
                return Call::Refused(format!(
                    "the Qwen4 engine has cells only in parts 3, 4, and 6, not {other}; use part 3, 4, or 6"
                ));
            }
        };
        if current != 0 || !owns_kv {
            return Call::Refused(format!(
                "a cells write needs an empty context that owns its K/V; this one has {current} tokens and owns_kv={owns_kv}"
            ));
        }
        if n == 0 || n > capacity {
            return Call::Refused(format!("{n} cells do not fit a context of capacity {capacity}"));
        }
        if bytes.len() as u64 != u64::from(n) * row {
            return Call::Refused(format!(
                "{n} rows of {row} bytes are {} bytes; the write has {}",
                u64::from(n) * row,
                bytes.len()
            ));
        }
        unsafe { (self.binding.cells_write)(self.engine, ptr, part, n, bytes.as_ptr()) };
        if unsafe { (self.binding.ctx_poisoned)(ptr) } {
            return Call::Failed("the cells write poisoned the context".to_owned());
        }
        if let Some(context) = self.contexts.get_mut(&id) {
            match part {
                3 => context.restored_kv = n,
                4 => context.restored_idx = n,
                6 => context.restored_mrope = n,
                _ => {}
            }
            if let Some(mtp) = context.mtp.as_mut() {
                mtp.window = None;
            }
        }
        Call::Ok
    }

    fn set_n(&mut self, id: u64, n: u32) -> Call {
        let context = match self.context(id) {
            Ok(context) => context,
            Err(call) => return call,
        };
        let ptr = context.ptr;
        let capacity = context.capacity;
        let poisoned = unsafe { (self.binding.ctx_poisoned)(ptr) };
        let current = unsafe { (self.binding.ctx_n)(ptr) };
        let owns_kv = unsafe { (self.binding.ctx_owns_kv)(ptr) };
        let restored = (
            context.restored_kv,
            context.restored_idx,
            context.restored_ple,
            context.restored_mrope,
            context.restored_mrope_cursor,
        );
        if poisoned {
            return Call::Refused(POISONED.to_owned());
        }
        if current != 0 || !owns_kv {
            return Call::Refused(format!(
                "set_n needs an empty context that owns its K/V; this one has {current} tokens and owns_kv={owns_kv}"
            ));
        }
        if n == 0 || n > capacity {
            return Call::Refused(format!("set_n({n}) is not in 1..=the capacity {capacity}"));
        }
        if restored != (n, n, true, n, true) {
            return Call::Refused(format!(
                "set_n({n}): K/V={}, idx_keys={}, ple_hist={}, mrope_pos={}, mrope_cursor={}",
                restored.0, restored.1, restored.2, restored.3, restored.4
            ));
        }
        unsafe { (self.binding.set_n)(self.engine, ptr, n) };
        if let (Some(host), Some(weights)) = (self.host.as_mut(), self.weights.as_ref()) {
            let ctx = unsafe { &*(ptr as *const crate::context::Qwen4Context) };
            unsafe { gpu_host::pool_context(&self.binding, self.engine, host, weights, ctx) };
        }
        if unsafe { (self.binding.ctx_poisoned)(ptr) } {
            return Call::Failed("set_n poisoned the context".to_owned());
        }
        if unsafe { (self.binding.ctx_n)(ptr) } != n {
            return Call::Failed(format!("set_n({n}) did not set the token count"));
        }
        if let Some(context) = self.contexts.get_mut(&id) {
            context.restored_kv = 0;
            context.restored_idx = 0;
            context.restored_ple = false;
            context.restored_mrope = 0;
            context.restored_mrope_cursor = false;
            if let Some(mtp) = context.mtp.as_mut() {
                mtp.reset(n);
            }
        }
        Call::Ok
    }

    fn clear(&mut self, id: u64) -> Call {
        let Some(context) = self.contexts.get_mut(&id) else {
            return Call::Refused(format!("context {id} is not in this engine"));
        };
        let (old, capacity) = (context.ptr, context.capacity);
        let mut mtp = context.mtp.take();
        let made = remake_context(
            old,
            capacity,
            |ptr| unsafe { (self.binding.ctx_free)(self.engine, ptr) },
            |cap| unsafe { (self.binding.ctx_new)(self.engine, cap, self.kv) },
            |ptr| unsafe { (self.binding.ctx_max)(ptr) },
        );
        match made {
            Ok(ptr) => {
                if let Some(slot) = mtp.as_mut() {
                    slot.reset(0);
                }
                self.contexts.insert(
                    id,
                    Context {
                        ptr,
                        capacity,
                        restored_kv: 0,
                        restored_idx: 0,
                        restored_ple: false,
                        restored_mrope: 0,
                        restored_mrope_cursor: false,
                        mtp,
                    },
                );
                Call::Ok
            }
            Err(message) => {
                if let Some(slot) = mtp {
                    unsafe { slot.free(&self.binding) };
                }
                self.contexts.remove(&id);
                Call::Failed(message)
            }
        }
    }

    fn seal(&mut self, id: u64) -> Call {
        let context = match self.context(id) {
            Ok(context) => context,
            Err(call) => return call,
        };
        let ptr = context.ptr;
        if unsafe { (self.binding.ctx_poisoned)(ptr) } {
            return Call::Refused(POISONED.to_owned());
        }
        let mut state = Aligned::zeroed(spec::GDN_STATE_BYTES as usize);
        unsafe { (self.binding.state_read)(self.engine, ptr, 0, state.as_mut_ptr()) };
        for (index, value) in state.f32_values().enumerate() {
            if !value.is_finite() || !rounds_to_finite(value) {
                return Call::Refused(format!(
                    "gdn_state[{index}] = {value} is not finite after a bf16 round; write finite values only"
                ));
            }
        }
        unsafe { (self.binding.round_gdn)(self.engine, ptr) };
        if unsafe { (self.binding.ctx_poisoned)(ptr) } {
            return Call::Failed("the seal poisoned the context".to_owned());
        }
        if let Some(context) = self.contexts.get_mut(&id)
            && let Some(mtp) = context.mtp.as_mut()
        {
            mtp.window = None;
        }
        Call::Ok
    }

    fn pass(&mut self, request: PassRequest) -> Result<PassReply, PassProblem> {
        let problem = |message: String| PassProblem { message, poison: false };
        match fast_mm() {
            Ok(value) if value == self.fast_mm => {}
            Ok(value) => {
                return Err(problem(format!(
                    "QWEN4_FAST_MM changed from {} to {} after the engine opened",
                    u8::from(self.fast_mm),
                    u8::from(value)
                )));
            }
            Err(error) => return Err(problem(error.to_string())),
        }
        match kv_format() {
            Ok(value) if value == self.kv => {}
            Ok(value) => {
                return Err(problem(format!(
                    "QWEN4_KV_F16 changed from {} to {} after the engine opened; the contexts hold {:?} cells",
                    u8::from(self.kv == KvFormat::F16),
                    u8::from(value == KvFormat::F16),
                    self.kv
                )));
            }
            Err(error) => return Err(problem(error.to_string())),
        }
        let count = request.contexts.len();
        if count == 0 || count > spec::MAX_SEGMENTS as usize {
            return Err(problem(format!(
                "a pass needs 1..={} segments; this one has {count}",
                spec::MAX_SEGMENTS
            )));
        }
        if request.lens.len() != count {
            return Err(problem("the segment and length counts differ".to_owned()));
        }
        let total: u32 = request.lens.iter().sum();
        if total as u64 != request.tokens.len() as u64 {
            return Err(problem("the lengths and the token count differ".to_owned()));
        }
        if total > spec::MAX_PASS_TOKENS {
            return Err(problem(format!(
                "{total} tokens are past the {}-token limit of a pass of the Qwen4 engine; split the pass",
                spec::MAX_PASS_TOKENS
            )));
        }
        let mut pointers = Vec::with_capacity(count);
        for id in &request.contexts {
            let context = self
                .contexts
                .get(id)
                .ok_or_else(|| problem(format!("context {id} is not in this engine")))?;
            if unsafe { (self.binding.ctx_poisoned)(context.ptr) } {
                return Err(problem(format!("context {id} is poisoned; free it")));
            }
            pointers.push(context.ptr);
        }

        let is_verify = self.mtp
            && count == 1
            && request.all_logit_rows
            && total <= spec::MAX_VERIFY_ROWS
            && self.contexts[&request.contexts[0]].mtp.is_some();

        for id in &request.contexts {
            if let Some(context) = self.contexts.get_mut(id)
                && let Some(mtp) = context.mtp.as_mut()
            {
                mtp.window = None;
            }
        }

        let mut verify_meta = None;
        let mut rewind = None;
        if is_verify {
            let id = request.contexts[0];
            let context = self.contexts.get_mut(&id).expect("checked above");
            let main_ctx = unsafe { &*(context.ptr as *const Qwen4Context) };
            let mtp = context.mtp.as_mut().expect("checked above");
            verify_meta = Some((
                main_ctx.n,
                main_ctx.ple_hist,
                main_ctx.mrope_cursor,
                mtp.has_last_h,
                mtp.ctx.n,
                mtp.base,
            ));
            unsafe { mtp.save_pre_verify(&self.binding, main_ctx) };
            if total > 1 {
                rewind = Some(mtp.mid_targets());
            }
        }

        // Run the 27-layer ViT for any image spans (with HeldRows cache) and stage slices into `"vis_rows"`.
        let mut device_rows: Vec<DeviceRowSlice> = Vec::with_capacity(request.images.len());
        let mut mrope: Vec<(Vec<[u32; 3]>, u32)> = Vec::new();
        if !request.images.is_empty() {
            let (Some(host), Some(vis_w), Some(vis_ws)) = (
                self.host.as_mut(),
                self.vision_weights.as_ref(),
                self.vision_ws.as_mut(),
            ) else {
                return Err(problem(
                    "this Qwen4 engine has no loaded vision tower; open a handle first".to_owned(),
                ));
            };
            let vis_rows_buf = host.scratch(
                &self.binding,
                "vis_rows",
                spec::MAX_PASS_TOKENS as usize * spec::EMBD as usize,
            );
            for img in &request.images {
                if !self.held_rows.holds(img.grid, img.hash)
                    && let Err(e) = unsafe {
                        vis_ws.run(
                            &self.binding,
                            vis_w,
                            img.grid.patch_h(),
                            img.grid.patch_w(),
                            &img.patches,
                            self.fast_mm,
                        )
                    }
                {
                    self.held_rows.forget();
                    return Err(problem(e));
                }
                let count = img.take_end - img.take_start;
                let embd = spec::EMBD as usize;
                unsafe {
                    let src = vis_ws.held_out.add(img.take_start as usize * embd);
                    let dst = vis_rows_buf.add(img.pass_row_start as usize * embd);
                    (self.binding.rt_memcpy)(
                        dst.cast(),
                        src.cast(),
                        (count as u64) * (embd as u64) * 4,
                        crate::context::Copy::DeviceToDevice as u32,
                    );
                }
                device_rows.push(DeviceRowSlice {
                    pass_row_start: img.pass_row_start,
                    count,
                });
            }
            mrope.reserve(count);
            for i in 0..count {
                let seg_imgs: Vec<&ImageUse> = request.images.iter().filter(|im| im.segment == i).collect();
                let start_cursor = unsafe { (*(pointers[i] as *const Qwen4Context)).mrope_cursor };
                mrope.push(media::compute_mrope_positions(
                    request.lens[i] as usize,
                    start_cursor,
                    &seg_imgs,
                ));
            }
        }

        let segments = binding::segments(&pointers, &request.lens, &request.tokens);
        let mut cuts = self.plan_cuts(&request).map_err(problem)?;
        let rows = if request.want_logits {
            if request.all_logit_rows { total as usize } else { count }
        } else {
            0
        };
        let mut logits = vec![0f32; rows * spec::VOCAB as usize];
        let buffer = request.want_logits.then_some(logits.as_mut_slice());
        let ms = match self.run_pass_cut(
            &segments,
            buffer,
            cuts.as_mut(),
            &request.latent_rows,
            &device_rows,
            &mrope,
            request.all_logit_rows,
            rewind,
        ) {
            Ok(ms) => ms,
            Err(PassStop::Refused(message)) => return Err(problem(message)),
            Err(PassStop::Stopped(message)) => return Err(PassProblem { message, poison: true }),
        };

        if self.mtp && request.contexts.iter().any(|id| self.contexts[id].mtp.is_some()) {
            let h_bytes = total as u64 * crate::mtp::H_ROW_BYTES;
            let mtp_h_save = {
                let host = self.host.as_mut().expect("pass succeeded with host");
                let h_buf = host.scratch(
                    &self.binding,
                    "h",
                    spec::MAX_PASS_TOKENS as usize * spec::HC_DIM as usize,
                );
                let save = host.scratch(
                    &self.binding,
                    "mtp_h_save",
                    spec::MAX_PASS_TOKENS as usize * spec::HC_DIM as usize,
                );
                unsafe {
                    (self.binding.rt_memcpy)(
                        save.cast(),
                        h_buf.cast(),
                        h_bytes,
                        crate::context::Copy::DeviceToDevice as u32,
                    );
                }
                save as *const f32
            };
            let mut r0 = 0usize;
            for (i, &id) in request.contexts.iter().enumerate() {
                let len = request.lens[i] as usize;
                let seg_toks = &request.tokens[r0..r0 + len];
                if self.contexts[&id].mtp.is_some() {
                    if is_verify {
                        let mtp = self.contexts.get_mut(&id).unwrap().mtp.as_mut().unwrap();
                        unsafe {
                            (self.binding.rt_memcpy)(
                                mtp.verify_h.cast(),
                                mtp_h_save.cast(),
                                (len as u64) * crate::mtp::H_ROW_BYTES,
                                crate::context::Copy::DeviceToDevice as u32,
                            );
                        }
                    }
                    if let Err(stop) = self.mtp_catch_up(id, seg_toks, mtp_h_save, r0) {
                        let main_n = unsafe { (self.binding.ctx_n)(self.contexts[&id].ptr) };
                        if let Some(mtp) = self.contexts.get_mut(&id).and_then(|c| c.mtp.as_mut()) {
                            mtp.reset(main_n);
                        }
                        // The main pass has already advanced slot state, so never return Refused ("nothing ran", D6).
                        let message = match stop {
                            PassStop::Refused(message) | PassStop::Stopped(message) => message,
                        };
                        return Err(PassProblem { message, poison: true });
                    }
                    let mtp = self.contexts.get_mut(&id).unwrap().mtp.as_mut().unwrap();
                    let last_src = unsafe { mtp_h_save.add((r0 + len - 1) * spec::HC_DIM as usize) };
                    unsafe {
                        (self.binding.rt_memcpy)(
                            mtp.last_h.cast(),
                            last_src.cast(),
                            crate::mtp::H_ROW_BYTES,
                            crate::context::Copy::DeviceToDevice as u32,
                        );
                    }
                    mtp.has_last_h = true;
                    if is_verify
                        && let Some((
                            base,
                            prev_ple_hist,
                            prev_mrope_cursor,
                            prev_has_last_h,
                            prev_mtp_n,
                            prev_mtp_base,
                        )) = verify_meta
                    {
                        mtp.window = Some(crate::mtp::VerifyWindow {
                            base,
                            end: base + total,
                            prev_ple_hist,
                            prev_mrope_cursor,
                            tokens: request.tokens.clone(),
                            prev_has_last_h,
                            prev_mtp_n,
                            prev_mtp_base,
                        });
                    }
                }
                r0 += len;
            }
        }

        let logits = request.want_logits.then(|| {
            if cfg!(target_endian = "little") {
                let bytes = std::mem::size_of_val(logits.as_slice());
                let mut out = vec![0u8; bytes];
                unsafe {
                    std::ptr::copy_nonoverlapping(logits.as_ptr().cast::<u8>(), out.as_mut_ptr(), bytes);
                }
                out
            } else {
                logits.iter().flat_map(|value| value.to_le_bytes()).collect()
            }
        });
        let taps = match cuts.map(Cuts::into_outputs).transpose() {
            Ok(taps) => taps.unwrap_or_default(),
            Err(message) => return Err(PassProblem { message, poison: true }),
        };
        Ok(PassReply { ms, logits, taps })
    }

    fn mtp_catch_up(&mut self, id: u64, seg_toks: &[i32], mtp_h_save: *const f32, r0: usize) -> Result<(), PassStop> {
        let len = seg_toks.len();
        let has_last_h = self.contexts[&id].mtp.as_ref().is_some_and(|m| m.has_last_h);
        if !has_last_h && len <= 1 {
            return Ok(());
        }
        let knobs = self.knobs(false).map_err(PassStop::Refused)?;
        let launch = LaunchKnobs::from(env_text).map_err(PassStop::Refused)?;
        let (Some(host), Some(weights), Some(mtp_weights)) =
            (self.host.as_mut(), self.weights.as_ref(), self.mtp_weights.as_ref())
        else {
            return Err(PassStop::Refused(
                "this engine has no MTP weights or pass host".to_owned(),
            ));
        };
        let mtp = self
            .contexts
            .get_mut(&id)
            .and_then(|c| c.mtp.as_mut())
            .ok_or_else(|| PassStop::Refused(format!("context {id} has no MTP state")))?;

        let chunk_max = spec::MTP_MAX_CHUNK as usize;
        let mut pos = if has_last_h { 0 } else { 1 };
        if has_last_h {
            let c_len = len.min(chunk_max);
            let h_in = if c_len == 1 {
                mtp.last_h as *const f32
            } else {
                let hin = host.scratch(&self.binding, "mtp_hin", chunk_max * spec::HC_DIM as usize);
                unsafe {
                    (self.binding.rt_memcpy)(
                        hin.cast(),
                        mtp.last_h.cast(),
                        crate::mtp::H_ROW_BYTES,
                        crate::context::Copy::DeviceToDevice as u32,
                    );
                    let src = mtp_h_save.add(r0 * spec::HC_DIM as usize);
                    (self.binding.rt_memcpy)(
                        hin.add(spec::HC_DIM as usize).cast(),
                        src.cast(),
                        ((c_len - 1) as u64) * crate::mtp::H_ROW_BYTES,
                        crate::context::Copy::DeviceToDevice as u32,
                    );
                }
                hin as *const f32
            };
            unsafe {
                gpu_host::run_mtp(
                    &self.binding,
                    self.engine,
                    host,
                    weights,
                    mtp_weights,
                    &mut mtp.ctx,
                    h_in,
                    &seg_toks[0..c_len],
                    knobs,
                    launch,
                    gpu_host::MtpReadout::None,
                )?;
            }
            pos = c_len;
        }
        while pos < len {
            let c_len = (len - pos).min(chunk_max);
            let h_in = unsafe { mtp_h_save.add((r0 + pos - 1) * spec::HC_DIM as usize) };
            unsafe {
                gpu_host::run_mtp(
                    &self.binding,
                    self.engine,
                    host,
                    weights,
                    mtp_weights,
                    &mut mtp.ctx,
                    h_in,
                    &seg_toks[pos..pos + c_len],
                    knobs,
                    launch,
                    gpu_host::MtpReadout::None,
                )?;
            }
            pos += c_len;
        }
        Ok(())
    }

    fn draft(&mut self, id: u64, anchor: u32) -> Result<DraftOut, DraftError> {
        if !self.mtp {
            return Err(DraftError::Refused(
                "this Qwen4 engine was opened without MTP drafting".to_owned(),
            ));
        }
        if anchor >= spec::VOCAB {
            return Err(DraftError::Refused(format!(
                "draft anchor token {anchor} is past the vocabulary of {}",
                spec::VOCAB
            )));
        }
        let Some(context) = self.contexts.get(&id) else {
            return Err(DraftError::Refused(format!("context {id} is not in this engine")));
        };
        let ptr = context.ptr;
        if unsafe { (self.binding.ctx_poisoned)(ptr) } {
            return Err(DraftError::Refused(POISONED.to_owned()));
        }
        let main_n = unsafe { (self.binding.ctx_n)(ptr) };
        if main_n == 0 {
            return Err(DraftError::Refused(
                "cannot draft on an empty context; feed at least one token first".to_owned(),
            ));
        }
        let Some(mtp) = context.mtp.as_ref() else {
            return Err(DraftError::Refused(format!("context {id} has no MTP state")));
        };
        if !mtp.has_last_h {
            return Err(DraftError::Refused(
                "the slot has no hidden state for MTP drafting after restore; feed one token first".to_owned(),
            ));
        }
        if u64::from(mtp.ctx.n) + u64::from(spec::DRAFT_MAX_K) > u64::from(mtp.ctx.max) {
            return Err(DraftError::Refused(format!(
                "MTP context full: {} + {} past capacity {}",
                mtp.ctx.n,
                spec::DRAFT_MAX_K,
                mtp.ctx.max
            )));
        }
        let knobs = self.knobs(true).map_err(DraftError::Refused)?;
        let launch = LaunchKnobs::from(env_text).map_err(DraftError::Refused)?;
        let (Some(host), Some(weights), Some(mtp_weights)) =
            (self.host.as_mut(), self.weights.as_ref(), self.mtp_weights.as_ref())
        else {
            return Err(DraftError::Refused(
                "this engine has no MTP weights or pass host".to_owned(),
            ));
        };
        let mtp = self
            .contexts
            .get_mut(&id)
            .and_then(|c| c.mtp.as_mut())
            .expect("checked above");
        let saved_n = mtp.ctx.n;
        let saved_pooled = mtp.ctx.pooled_n;
        let h_buf = host.scratch(
            &self.binding,
            "h",
            spec::MAX_PASS_TOKENS as usize * spec::HC_DIM as usize,
        );
        let mtp_hin = host.scratch(
            &self.binding,
            "mtp_hin",
            spec::MTP_MAX_CHUNK as usize * spec::HC_DIM as usize,
        );
        let mut tokens = Vec::with_capacity(spec::DRAFT_MAX_K as usize);
        let mut confidence = Vec::with_capacity(spec::DRAFT_MAX_K as usize);
        let mut cur_tok = anchor as i32;

        for step in 0..spec::DRAFT_MAX_K as usize {
            let h_in = if step == 0 {
                mtp.last_h as *const f32
            } else {
                mtp_hin as *const f32
            };
            let mut out = (0u32, 0.0f32);
            let run = unsafe {
                gpu_host::run_mtp(
                    &self.binding,
                    self.engine,
                    host,
                    weights,
                    mtp_weights,
                    &mut mtp.ctx,
                    h_in,
                    &[cur_tok],
                    knobs,
                    launch,
                    gpu_host::MtpReadout::Argmax(&mut out),
                )
            };
            if let Err(stop) = run {
                return match stop {
                    PassStop::Refused(msg) => {
                        mtp.ctx.n = saved_n;
                        mtp.ctx.pooled_n = saved_pooled;
                        Err(DraftError::Refused(msg))
                    }
                    PassStop::Stopped(msg) => {
                        mtp.reset(main_n);
                        Err(DraftError::Failed(msg))
                    }
                };
            }
            let (tok, conf) = out;
            tokens.push(tok);
            confidence.push(conf);
            if step + 1 < spec::DRAFT_MAX_K as usize {
                unsafe {
                    (self.binding.rt_memcpy)(
                        mtp_hin.cast(),
                        h_buf.cast(),
                        crate::mtp::H_ROW_BYTES,
                        crate::context::Copy::DeviceToDevice as u32,
                    );
                }
                cur_tok = tok as i32;
            }
        }
        mtp.ctx.n = saved_n;
        mtp.ctx.pooled_n = saved_pooled;
        Ok(DraftOut { tokens, confidence })
    }

    fn rewind(&mut self, id: u64, to: u32) -> Call {
        if !self.mtp {
            return Call::Refused("this Qwen4 engine was opened without MTP drafting".to_owned());
        }
        let Some(context) = self.contexts.get_mut(&id) else {
            return Call::Refused(format!("context {id} is not in this engine"));
        };
        if unsafe { (self.binding.ctx_poisoned)(context.ptr) } {
            return Call::Refused(POISONED.to_owned());
        }
        let Some(mtp) = context.mtp.as_mut() else {
            return Call::Refused(format!("context {id} has no MTP state"));
        };
        let Some(win) = mtp.window.as_ref() else {
            return Call::Refused("no active verify pass to rewind on this slot".to_owned());
        };
        if to < win.base || to > win.end {
            return Call::Refused(format!(
                "rewind target {to} is outside the last verify pass {}..={}",
                win.base, win.end
            ));
        }
        let main_ctx = unsafe { &mut *(context.ptr as *mut Qwen4Context) };
        if main_ctx.n != win.end {
            return Call::Refused(format!(
                "context token count {} differs from last verify pass end {}",
                main_ctx.n, win.end
            ));
        }
        let win = mtp.window.take().expect("checked above");
        if to < win.end {
            let kept = (to - win.base) as usize;
            unsafe { mtp.restore_snapshot(&self.binding, main_ctx, kept) };
            main_ctx.n = to;
            main_ctx.pooled_n = to / spec::IDX_COMPRESS_RATIO;
            main_ctx.ple_hist = win.ple_hist_at(to);
            main_ctx.mrope_cursor = win.prev_mrope_cursor + (to - win.base);
            if kept == 0 {
                mtp.has_last_h = win.prev_has_last_h;
                mtp.base = win.prev_mtp_base;
                mtp.ctx.n = win.prev_mtp_n;
                mtp.ctx.pooled_n = win.prev_mtp_n / spec::IDX_COMPRESS_RATIO;
                if win.prev_has_last_h {
                    unsafe {
                        (self.binding.rt_memcpy)(
                            mtp.last_h.cast(),
                            mtp.prev_last_h.cast(),
                            crate::mtp::H_ROW_BYTES,
                            crate::context::Copy::DeviceToDevice as u32,
                        );
                    }
                }
            } else {
                let src = unsafe { mtp.verify_h.add((kept - 1) * spec::HC_DIM as usize) };
                unsafe {
                    (self.binding.rt_memcpy)(
                        mtp.last_h.cast(),
                        src.cast(),
                        crate::mtp::H_ROW_BYTES,
                        crate::context::Copy::DeviceToDevice as u32,
                    );
                }
                mtp.has_last_h = true;
                mtp.base = win.prev_mtp_base;
                mtp.ctx.n = to.saturating_sub(1).saturating_sub(mtp.base);
                mtp.ctx.pooled_n = mtp.ctx.n / spec::IDX_COMPRESS_RATIO;
            }
        }
        Call::Ok
    }

    fn encode_image(&mut self, grid_h: u32, grid_w: u32, patches: &[f32]) -> Result<Vec<f32>, String> {
        let (Some(vis_w), Some(vis_ws)) = (self.vision_weights.as_ref(), self.vision_ws.as_mut()) else {
            return Err("vision tower is not loaded".to_owned());
        };
        self.held_rows.forget();
        let out_ptr = unsafe { vis_ws.run(&self.binding, vis_w, grid_h, grid_w, patches, self.fast_mm) }?;
        let t_img = (grid_h as usize * grid_w as usize) / 4;
        let mut out = vec![0.0f32; t_img * spec::EMBD as usize];
        unsafe {
            (self.binding.rt_memcpy)(
                out.as_mut_ptr().cast(),
                out_ptr.cast(),
                std::mem::size_of_val(out.as_slice()) as u64,
                crate::context::Copy::DeviceToHost as u32,
            );
        }
        Ok(out)
    }

    fn plan_cuts(&self, request: &PassRequest) -> Result<Option<Cuts>, String> {
        let count = request.contexts.len();
        if request.wants.len() != count || request.control.len() != count {
            return Err("the segment, logit-row and control-list counts differ".to_owned());
        }
        let steered = request.control.iter().any(|list| !list.is_empty());
        if !steered && !request.taps.any() {
            return Ok(None);
        }
        let shapes: Vec<SegmentShape> = (0..count)
            .map(|i| SegmentShape {
                rows: request.lens[i] as usize,
                logit_row: request.wants[i],
                control: &request.control[i],
            })
            .collect();
        let cuts = Cuts::new(&shapes, request.taps)?;
        if steered {
            let table = self.host.as_ref().and_then(|host| host.control.as_ref());
            let Some(table) = table else {
                return Err("the pass has control items, but the engine has no control table".to_owned());
            };
            let lists: Vec<&[ControlItem]> = request.control.iter().map(Vec::as_slice).collect();
            if let Some(problem) = table.unwritten(&lists) {
                return Err(problem);
            }
        }
        Ok(Some(cuts))
    }

    fn make_control_table(&mut self) {
        if let Some(host) = self.host.as_mut() {
            host.control = Some(unsafe { ControlTable::new(&self.binding) });
        }
    }

    fn control_write(&mut self, index: u32, bytes: &[u8]) -> Result<(), String> {
        let Some(table) = self.host.as_mut().and_then(|host| host.control.as_mut()) else {
            return Err("the engine has no control table".to_owned());
        };
        unsafe { table.write(&self.binding, index, bytes) }
    }

    fn knobs(&self, _want_logits: bool) -> Result<Knobs, String> {
        Knobs::from(self.fast_mm, env_text)
    }

    fn run_pass(&mut self, segments: &[Qwen4Segment], logits: Option<&mut [f32]>) -> Result<f64, PassStop> {
        self.run_pass_cut(segments, logits, None, &[], &[], &[], false, None)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_pass_cut(
        &mut self,
        segments: &[Qwen4Segment],
        logits: Option<&mut [f32]>,
        cuts: Option<&mut Cuts>,
        latent_rows: &[LatentOverride],
        device_rows: &[DeviceRowSlice],
        mrope: &[(Vec<[u32; 3]>, u32)],
        all_logit_rows: bool,
        rewind: Option<crate::pass::RewindTargets>,
    ) -> Result<f64, PassStop> {
        if let Some(problem) = gpu_host::segments_problem(segments) {
            return Err(PassStop::Refused(problem));
        }
        for (index, segment) in segments.iter().enumerate() {
            if unsafe { (self.binding.ctx_poisoned)(segment.context) } {
                return Err(PassStop::Refused(format!(
                    "segment {index}: the context is poisoned; free it"
                )));
            }
        }
        if let Some(logits) = &logits {
            let expected_rows = if all_logit_rows {
                segments.iter().map(|s| s.t as usize).sum()
            } else {
                segments.len()
            };
            assert_eq!(
                logits.len(),
                expected_rows * spec::VOCAB as usize,
                "the logits buffer must hold one row of VOCAB values for each requested logit row"
            );
        }
        let knobs = self.knobs(logits.is_some()).map_err(PassStop::Refused)?;
        let launch = LaunchKnobs::from(env_text).map_err(PassStop::Refused)?;
        let ple = self.ple_rows(segments).map_err(PassStop::Refused)?;
        let (Some(host), Some(weights)) = (self.host.as_mut(), self.weights.as_ref()) else {
            return Err(PassStop::Refused("this engine has no pass host".to_owned()));
        };
        let input = PassIn {
            segments,
            ple: &ple,
            knobs,
            launch,
            cuts,
            latent_rows,
            device_rows,
            mrope,
            all_logit_rows,
            rewind,
        };
        unsafe { gpu_host::run_pass(&self.binding, self.engine, host, weights, input, logits) }
    }

    fn ple_rows(&self, segments: &[Qwen4Segment]) -> Result<Vec<f32>, String> {
        let Some(ple) = &self.ple else {
            return Err("this engine has no PLE table".to_owned());
        };
        let embd = spec::EMBD as usize;
        let tokens: usize = segments.iter().map(|s| s.t as usize).sum();
        let mut rows = vec![0f32; tokens * embd];
        let mut at = 0;
        for (index, segment) in segments.iter().enumerate() {
            if segment.context.is_null() || segment.tokens.is_null() {
                return Err(format!("segment {index}: no context or no tokens pointer"));
            }
            if unsafe { (self.binding.ctx_poisoned)(segment.context) } {
                return Err(format!("segment {index}: the context is poisoned; free it"));
            }
            let mut history = [0i32; 2];
            unsafe { (self.binding.state_read)(self.engine, segment.context, 5, history.as_mut_ptr().cast()) };
            let seg_tokens = unsafe { std::slice::from_raw_parts(segment.tokens, segment.t as usize) };
            let end = at + seg_tokens.len() * embd;
            ple.gather(history, seg_tokens, &mut rows[at..end])?;
            at = end;
        }
        Ok(rows)
    }

    fn context(&self, id: u64) -> Result<&Context, Call> {
        self.contexts
            .get(&id)
            .ok_or_else(|| Call::Refused(format!("context {id} is not in this engine")))
    }
}

#[repr(align(8))]
#[derive(Clone, Copy)]
struct Word([u8; 8]);

struct Aligned {
    words: Vec<Word>,
    len: usize,
}

impl Aligned {
    fn zeroed(len: usize) -> Self {
        Self {
            words: vec![Word([0; 8]); len.div_ceil(8)],
            len,
        }
    }

    fn copy(bytes: &[u8]) -> Self {
        let mut buffer = Self::zeroed(bytes.len());
        for (word, chunk) in buffer.words.iter_mut().zip(bytes.chunks(8)) {
            word.0[..chunk.len()].copy_from_slice(chunk);
        }
        buffer
    }

    fn len(&self) -> usize {
        self.len
    }

    fn to_vec(&self) -> Vec<u8> {
        self.words.iter().flat_map(|word| word.0).take(self.len).collect()
    }

    fn f32_values(&self) -> impl Iterator<Item = f32> + '_ {
        (0..self.len / 4).map(move |index| {
            let start = index * 4;
            let word = self.words[start / 8].0;
            let offset = start % 8;
            f32::from_ne_bytes([word[offset], word[offset + 1], word[offset + 2], word[offset + 3]])
        })
    }

    fn as_ptr(&self) -> *const c_void {
        self.words.as_ptr().cast()
    }

    fn as_mut_ptr(&mut self) -> *mut c_void {
        self.words.as_mut_ptr().cast()
    }
}

fn rounds_to_finite(value: f32) -> bool {
    let bits = value.to_bits();
    let rounded = bits.wrapping_add(0x7fff + ((bits >> 16) & 1)) & 0xffff_0000;
    f32::from_bits(rounded).is_finite()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fast_mm_and_watchdog_parsing() {
        assert_eq!(head_format_from(None), Ok(arena::HeadFormat::Bf16));
        assert_eq!(head_format_from(Some("0")), Ok(arena::HeadFormat::Bf16));
        assert_eq!(head_format_from(Some("1")), Ok(arena::HeadFormat::Int8G128));
        assert!(head_format_from(Some("2")).is_err());
        assert!(head_format_from(Some("")).is_err());
        assert_eq!(fast_mm_from(None), Ok(true));
        assert_eq!(fast_mm_from(Some("1")), Ok(true));
        assert_eq!(fast_mm_from(Some("0")), Ok(false));
        assert!(fast_mm_from(Some("2")).is_err());
        // `QWEN4_KV_F16` moves bits, so f16 cells need exactly "1".
        assert_eq!(kv_format_from(None), Ok(KvFormat::F32));
        assert_eq!(kv_format_from(Some("0")), Ok(KvFormat::F32));
        assert_eq!(kv_format_from(Some("1")), Ok(KvFormat::F16));
        assert!(kv_format_from(Some("")).is_err());
        assert!(kv_format_from(Some("yes")).is_err());

        assert_eq!(watchdog_deadline(None), Ok(10.0));
        assert_eq!(watchdog_deadline(Some("30")), Ok(30.0));
        assert!(watchdog_deadline(Some("0")).is_err());
        assert!(watchdog_deadline(Some("3601")).is_err());
    }

    #[test]
    fn memory_floor_and_rounds_to_finite() {
        assert!(memory_problem("test", MEMORY_FLOOR + 1024, 1024).is_ok());
        assert!(memory_problem("test", MEMORY_FLOOR + 1023, 1024).is_err());
        assert!(open_memory_problem(1024, MEMORY_FLOOR, 1024).is_ok());
        assert!(open_memory_problem(1024, MEMORY_FLOOR, 1023).is_err());
        assert!(rounds_to_finite(1.0));
        assert!(rounds_to_finite(3.38e38));
        assert!(!rounds_to_finite(f32::MAX));
    }
}
