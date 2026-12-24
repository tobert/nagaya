//! The council service for one served model (spec 11): builds, snapshots, pins and specs, with no HTTP.
//!
//! A [`Service`] holds an engine, the family library of the engine, the store and the ledger, through the [`Ports`]
//! of the process. A route calls its methods, and each call blocks until the job ends. The routes of step 6 run the
//! calls on a blocking thread.

pub mod build;
mod cartridges;
pub use cartridges::Exported;
pub mod control;
pub mod decisions;
pub mod drafts;
pub mod ensemble;
pub mod error;
pub mod generations;
pub mod in_flight;
pub mod pins;
pub mod reads;
pub mod records;
pub mod slots;
pub mod specs;
pub mod speech_out;
pub mod staging;
pub mod trace;
pub mod vectors;

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use nagaya_abi::{Capability, CyclesLimit, Engine, LayerLoop, Limits};
use nagaya_api::Invalid;
use nagaya_api::context::{Context, SnapshotInfo, Tier as SnapshotTier, Usage};
use nagaya_api::decision::DecisionIdentity;
use nagaya_api::generation::GenerationDone;
use nagaya_api::pins::{PinHeld, PinOwner, PinsPut, PinsPutResult, RecordHeld, SnapshotDetail, validate_owner};
use nagaya_api::spec::{HeldSpec, SpecRules};
use nagaya_api::{ContextId, SnapshotId};
use nagaya_model::build::{
    BoundaryRecipe, Seal, boundary_recipes, cycles_in_recipe, range_recipe, recipes_with_cuts, root_recipe,
    root_recipe_with_lab, seal_recipes,
};
use nagaya_model::family::{Boundary, Family, MediaInput, Rendering};
use nagaya_sched::{Class, IntervalCopies, IntervalPolicy};
use nagaya_store::{ContentId, EntryState, RecipeId, Store, Tier};
use serde::Serialize;
use serde_json::Value;

use self::build::{BuildBody, ContextBody, Cut, Finished, JobControl, LookupBody, Outcome, Shared, Then};
use self::control::{ControlTable, Fit};
use self::error::ServiceError;
use self::pins::{OwnerPins, PinBook, owner_key};
use self::records::{HeadNote, Records};
use self::slots::SlotPool;
use self::specs::Specs;
use crate::jobs::{JobBody, JobSpec, Ran};
use crate::park::identity_digest;
use crate::process::{ContextChargeError, Ports, SubmitError};

/// The time in milliseconds. The service reads its clock for the store and for pins. Tests set their own.
pub type Clock = Arc<dyn Fn() -> u64 + Send + Sync>;

/// The clock of the process: milliseconds since the Unix epoch.
pub fn system_clock() -> Clock {
    Arc::new(|| {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("the clock is before the epoch")
            .as_millis() as u64
    })
}

/// How a request is scheduled (spec 5.3, 5.4). It never changes a number.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Schedule {
    /// The class of the job.
    pub class: Class,
    /// The priority of the job. A higher priority goes first in its class.
    pub priority: i32,
}

impl Default for Schedule {
    fn default() -> Self {
        Self {
            class: Class::Interactive,
            priority: 0,
        }
    }
}

impl Schedule {
    /// The schedule of a request, from its optional `class` and `priority` (nagaya-api "Served models").
    pub fn of(class: Option<nagaya_api::identity::Class>, priority: Option<i32>) -> Self {
        Self {
            class: match class.unwrap_or_default() {
                nagaya_api::identity::Class::Interactive => Class::Interactive,
                nagaya_api::identity::Class::Batch => Class::Batch,
            },
            priority: priority.unwrap_or(0),
        }
    }
}

/// What the service needs to know about its served model.
#[derive(Clone, Debug)]
pub struct ServiceConfig {
    /// The served model: the `model` of the council identity.
    pub model: String,
    /// The name of the engine in the placement profile.
    pub engine: String,
    /// The most tokens of a context, or of a prompt and its reply (nagaya-api "Identity, limits, capabilities").
    pub context_tokens: usize,
    /// The most tokens of a context that a decision reads, not counting the spec and the case after it.
    pub decision_context_tokens: usize,
    /// The most contexts of one decision, at most 8.
    pub contexts_per_decision: usize,
    /// The most bytes of a case.
    pub case_bytes: usize,
    /// The `timeout_ms` of a decision that sends none.
    pub default_timeout_ms: u64,
    /// The sample settings of a generation that does not send them (spec 11.2).
    pub sample: SampleDefaults,
    /// The most snapshot bytes that all pins keep together.
    pub pin_bytes: u64,
    /// The most context records that the server holds when no pin keeps one (spec 6.17).
    pub context_records: usize,
    /// What a spec may hold.
    pub spec_rules: SpecRules,
    /// The other engines of the server, whose snapshots this service reads and pins too: snapshots and pins belong to
    /// the server (nagaya-api "Served models"), such as those of a speech engine (spec 11.8a). Each is the name of the
    /// engine in the profile and its served model.
    pub peers: Vec<(String, String)>,
    /// The speech path of a served model that also speaks (spec 11.11), from its family library. `None` writes text
    /// only.
    pub speech: Option<speech_out::SpeechOut>,
    /// True when a generation drafts on an engine that declares `drafts` (engine-abi "Drafts"; spec 6.14: "Drafts are
    /// a setting of the served model"). The default is true.
    pub drafts: bool,
    /// The highest temperature at which a sampled generation drafts. A greedy one (temperature 0 or `top_k` 1) always
    /// drafts. Decided 2026-11-30: 0, so only greedy requests draft, until the speed gates of the GB10 engine measure
    /// the threshold (DFlash2 design 1.7).
    pub drafts_max_temperature: f64,
}

/// The sample settings that a generation takes when its request does not name them. Each engine has its own
/// (spec 11.2).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SampleDefaults {
    /// The temperature. 0 is greedy.
    pub temperature: f64,
    /// The top_p filter. 1 is off.
    pub top_p: f64,
    /// The top_k filter. 0 is off.
    pub top_k: u64,
    /// The min_p filter. 0 is off.
    pub min_p: f64,
}

impl Default for SampleDefaults {
    /// No filter, at temperature 1.
    fn default() -> Self {
        Self {
            temperature: 1.0,
            top_p: 1.0,
            top_k: 0,
            min_p: 0.0,
        }
    }
}

impl ServiceConfig {
    /// A config with the default limits: the decision limits of the first Gemma 4 engine (nagaya-api "Identity, limits,
    /// capabilities").
    pub fn new(model: &str, engine: &str) -> Self {
        Self {
            model: model.to_owned(),
            engine: engine.to_owned(),
            context_tokens: 4096,
            decision_context_tokens: 3072,
            contexts_per_decision: nagaya_api::decision::MAX_CONTEXTS,
            case_bytes: 65536,
            default_timeout_ms: 30_000,
            sample: SampleDefaults::default(),
            pin_bytes: 1 << 30,
            context_records: records::CONTEXT_RECORDS,
            spec_rules: SpecRules::default(),
            peers: Vec::new(),
            speech: None,
            drafts: true,
            drafts_max_temperature: 0.0,
        }
    }
}

/// The result of a build (nagaya-api "Contexts").
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Built {
    /// The snapshot at the end of the context. A dry run that finds none held gives `None` (spec 11.3c).
    pub head: Option<SnapshotId>,
    /// The snapshot that the build started from.
    pub from: Option<SnapshotId>,
    /// The tokens of the context, the tokens kept and the tokens fed.
    pub usage: Usage,
    pub cartridge: Option<nagaya_api::context::CartridgeUsage>,
    /// The snapshots that the store holds at the boundaries when the build ends. A dry run lists none.
    pub snapshots: Vec<SnapshotInfo>,
    /// The recipe of the head. A dry run that finds no held head names the head with it (spec 11.3c).
    pub head_recipe: nagaya_store::RecipeId,
    /// The record of the context. A dry run holds none (nagaya-api "Context records").
    pub context: Option<ContextId>,
}

/// The pins of one owner (nagaya-api "Snapshots and pins").
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct PinListing {
    /// The owner.
    pub owner: String,
    /// The snapshots that the owner pinned.
    pub snapshots: Vec<SnapshotId>,
    /// The context records that the owner pinned.
    pub contexts: Vec<ContextId>,
    /// The seconds until the pins end.
    pub expires_in_s: u64,
}

/// The work of a one-quantum job: it gets the engines of the group.
type Work<T> = Box<dyn FnOnce(&mut [Box<dyn Engine>]) -> T + Send>;

/// A job body that runs a closure once.
struct Once<T: Send + 'static> {
    work: Option<Work<T>>,
    tx: mpsc::Sender<Result<T, ServiceError>>,
}

impl<T: Send + 'static> JobBody for Once<T> {
    fn run(&mut self, _kind: nagaya_abi::Kind, engines: &mut [Box<dyn Engine>]) -> Ran {
        let work = self.work.take().expect("a one-quantum job runs once");
        let _ = self.tx.send(Ok(work(engines)));
        Ran::Done
    }

    fn unavailable(&mut self, engine: &str, state: nagaya_telemetry::EngineState) {
        let _ = self.tx.send(Err(ServiceError::Unavailable {
            engine: engine.to_owned(),
            state,
        }));
    }

    fn request(&self) -> &'static str {
        // The only one-quantum job asks the engine for its identity and limits when the service attaches.
        "attach"
    }
}

/// The charge of a context on the ledger. The charge ends with `release`, and also when the guard drops.
struct Charge<'a> {
    ports: &'a Ports,
    engine: &'a str,
    held: bool,
}

impl<'a> Charge<'a> {
    fn take(ports: &'a Ports, engine: &'a str) -> Result<Self, ServiceError> {
        ports.admit_context(engine).map_err(|error| match error {
            ContextChargeError::Stopping => ServiceError::Stopping,
            ContextChargeError::Ledger(error @ nagaya_ledger::LedgerError::ContextRefused(_)) => {
                ServiceError::ContextRefused(error)
            }
            ContextChargeError::Ledger(error) => ServiceError::internal(error.to_string()),
            // The engine leaves the profile and drains, so it is not ready (spec 3.3a).
            ContextChargeError::Leaving(engine) => ServiceError::Unavailable {
                engine,
                state: nagaya_telemetry::EngineState::Draining,
            },
        })?;
        Ok(Self {
            ports,
            engine,
            held: true,
        })
    }

    fn release(mut self) -> Result<(), ServiceError> {
        self.held = false;
        match self.ports.release_context(self.engine) {
            Ok(()) => Ok(()),
            // A stopped ledger has no charge left to release.
            Err(ContextChargeError::Stopping) => Ok(()),
            Err(error @ (ContextChargeError::Ledger(_) | ContextChargeError::Leaving(_))) => {
                Err(ServiceError::internal(error.to_string()))
            }
        }
    }
}

impl Drop for Charge<'_> {
    fn drop(&mut self) {
        if self.held {
            // The caller went away without `release`, for example on a panic. Release the bytes. A release that
            // fails leaves the ledger wrong, and the process stops (spec 4.2, 8.5).
            if let Err(error) = self.ports.release_context(self.engine) {
                self.ports
                    .release_failed(&format!("a context charge for engine `{}`", self.engine), &error);
            }
        }
    }
}

/// The specs, the pin book and the context records of the server: the files in the store directory (spec 11.7,
/// "Several text models in one process", and 6.17). The server opens them once, and each text service holds a clone,
/// so two services never write one file. A clone is a handle to the same specs, the same book and the same records.
#[derive(Clone)]
pub struct ServerFiles {
    specs: Arc<Mutex<Specs>>,
    pins: Arc<Mutex<PinBook>>,
    records: Arc<Mutex<Records>>,
}

impl ServerFiles {
    /// Open the specs, the pin book and the context records in `store_dir`. `rules` are what a held spec may hold,
    /// and `context_records` is the most records that the server holds.
    pub fn open(store_dir: &Path, rules: SpecRules, context_records: usize) -> Result<Self, ServiceError> {
        Ok(Self {
            specs: Arc::new(Mutex::new(Specs::open(store_dir, rules)?)),
            pins: Arc::new(Mutex::new(PinBook::open(store_dir)?)),
            records: Arc::new(Mutex::new(Records::open_with(store_dir, context_records)?)),
        })
    }
}

/// The council service of one served model.
pub struct Service {
    ports: Ports,
    family: Arc<dyn Family>,
    config: ServiceConfig,
    group: usize,
    /// The place of the engine in its group, which each job names (spec 3.3a).
    index: usize,
    shared: Arc<Shared>,
    root: nagaya_store::RecipeId,
    identity: nagaya_abi::Identity,
    /// The specs of the server, which each text service shares.
    specs: Arc<Mutex<Specs>>,
    /// The pin book of the server, which each text service shares. Lock order: take `pins` before the store
    /// (`shared.store`), never the store before `pins`. A method that needs both locks `pins` first. Two methods that
    /// lock in two orders can wait for each other for ever.
    pins: Arc<Mutex<PinBook>>,
    /// The context records of the server, which each text service shares (spec 6.17). Lock order: `pins`, then the
    /// store, then `records`.
    records: Arc<Mutex<Records>>,
    /// The objects of the process, where a context finds its control vectors and its media parts (spec 6.15, 11.11,
    /// 11.12). The process sets it once, when it has an object store. With none, each object part that passes rules 1
    /// and 2 is a 404.
    objects: OnceLock<Arc<Mutex<nagaya_store::objects::ObjectStore>>>,
    /// The codes of each audio output that this service wrote, by content id (spec 11.11, "Codes").
    output_codes: Arc<CodesBook>,
    /// The calibration and the rate of the drafts of the served model, when its engine declares `drafts`. Its jobs share
    /// it; it starts from the prior at each attach.
    drafts: Option<Arc<Mutex<drafts::DraftStats>>>,
}

/// The most `assistant` messages of a context whose records a build reads for a head note (spec 6.14, "The search").
pub const HEAD_SEARCH: usize = 4;

/// The held snapshots where a job may start, other than the plain boundaries of its plan ([`Service::starts`]).
pub(crate) struct Starts {
    /// The cuts, from the highest down.
    pub cuts: Vec<Cut>,
    /// The open text of a continuation up to a held seal inside it.
    pub extension: Option<build::Extension>,
    /// The decoded heads among the seals of the cuts and of the extension: the recipe of each, and the tokens of its
    /// prompt (spec 6.14).
    pub decoded: BTreeMap<RecipeId, usize>,
}

/// The root recipe of a context, its control list, its layer loop and its count of cycles, after the checks (spec
/// 11.12, 11.16, 11.17).
pub(crate) struct Steer {
    /// The root of the plain model, or the root with the list, the loop and the count as the lab state.
    pub root: RecipeId,
    /// The list, with the claim of its vectors. `None` for a context with no list.
    pub control: Option<JobControl>,
    /// The span of layers that runs more than once. `None` for a context with no loop.
    pub layer_loop: Option<LayerLoop>,
    /// The count of cycles that runs: the context's, or the default of the engine. `None` for an engine with no
    /// cycles.
    pub cycles: Option<u8>,
}

/// The codes of each audio output that a service wrote, by content id (spec 11.11, "Codes").
#[derive(Default)]
pub(crate) struct CodesBook(pub(crate) Mutex<std::collections::BTreeMap<ContentId, Vec<u32>>>);

impl nagaya_model::family::OutputCodes for CodesBook {
    fn codes(&self, id: &str) -> Option<Vec<u32>> {
        let id = ContentId::from_hex(id.strip_prefix("blake3:")?).ok()?;
        self.0.lock().expect("the code lock is poisoned").get(&id).cloned()
    }
}

/// The objects that a request reads, for `usage.media.read` (nagaya-api "Generations"): each distinct object once.
pub(crate) type MediaRead = Option<nagaya_api::context::MediaUsage>;

impl Service {
    /// The first failure that the service saw outside a call, or `None`: a release of a ledger charge that failed.
    pub fn failure(&self) -> Option<String> {
        self.ports.failure()
    }

    /// Attach a service to an engine of the process.
    ///
    /// The engine must have the parts and slots capabilities, and its limits must name slots and pass inputs. The
    /// call reads the identity and the limits of the engine on its group thread. It opens the specs and the pins in
    /// `store_dir`. A process with several text services gives each the same files with [`Service::attach_to`].
    pub fn attach(
        ports: Ports,
        family: Arc<dyn Family>,
        store_dir: &Path,
        config: ServiceConfig,
    ) -> Result<Self, ServiceError> {
        Self::attach_with_clock(ports, family, store_dir, config, system_clock())
    }

    /// Like [`Service::attach`], for an engine that is not loaded: the identity and the limits come from the
    /// engine's description (`Factory::describe`), and the service asks the engine nothing (spec 11.1).
    pub fn attach_described(
        ports: Ports,
        family: Arc<dyn Family>,
        store_dir: &Path,
        config: ServiceConfig,
        identity: nagaya_abi::Identity,
        limits: Limits,
    ) -> Result<Self, ServiceError> {
        let files = ServerFiles::open(store_dir, config.spec_rules, config.context_records)?;
        Self::attach_to(ports, family, files, config, Some((identity, limits)))
    }

    /// Attach a service that shares the specs and the pin book of the server (spec 11.7). `described` holds the
    /// identity and the limits of an engine that is not loaded, as [`Service::attach_described`] takes them.
    pub fn attach_to(
        ports: Ports,
        family: Arc<dyn Family>,
        files: ServerFiles,
        config: ServiceConfig,
        described: Option<(nagaya_abi::Identity, Limits)>,
    ) -> Result<Self, ServiceError> {
        Self::attach_facts(ports, family, files, config, system_clock(), described)
    }

    /// Like [`Service::attach`], with a clock that the caller chooses.
    pub fn attach_with_clock(
        ports: Ports,
        family: Arc<dyn Family>,
        store_dir: &Path,
        config: ServiceConfig,
        clock: Clock,
    ) -> Result<Self, ServiceError> {
        let files = ServerFiles::open(store_dir, config.spec_rules, config.context_records)?;
        Self::attach_facts(ports, family, files, config, clock, None)
    }

    /// Attach with the facts of a description, or with the facts that the loaded engine gives.
    fn attach_facts(
        ports: Ports,
        family: Arc<dyn Family>,
        files: ServerFiles,
        config: ServiceConfig,
        clock: Clock,
        described: Option<(nagaya_abi::Identity, Limits)>,
    ) -> Result<Self, ServiceError> {
        let (group, index) = ports.locate(&config.engine).ok_or_else(|| {
            ServiceError::internal(format!(
                "the profile has no engine named `{}`; serve a model that the profile holds",
                config.engine
            ))
        })?;
        let store = ports
            .store()
            .cloned()
            .ok_or_else(|| ServiceError::internal("the process has no store; start it with a store directory"))?;
        let (identity, limits, usable): (nagaya_abi::Identity, Limits, bool) = match described {
            // A description declares its capabilities; the accessors answer when the engine loads.
            Some((identity, limits)) => (identity, limits, true),
            None => {
                let (tx, rx) = mpsc::channel();
                let work = move |engines: &mut [Box<dyn Engine>]| {
                    let engine = &mut engines[index];
                    let usable = engine.parts().is_some() && engine.slots().is_some();
                    (engine.identity(), engine.limits(), usable)
                };
                submit(
                    &ports,
                    (group, index),
                    Schedule::default(),
                    None,
                    nagaya_abi::Kind::Read,
                    Box::new(Once {
                        work: Some(Box::new(work)),
                        tx,
                    }),
                )?;
                rx.recv().map_err(|_| ServiceError::Cancelled)??
            }
        };
        if !usable
            || !limits.capabilities.contains(&Capability::Parts)
            || !limits.capabilities.contains(&Capability::Slots)
        {
            return Err(ServiceError::internal(format!(
                "the engine `{}` lacks the parts or slots capability, which a build needs",
                config.engine
            )));
        }
        if limits.max_pass_inputs == 0 || limits.slots.iter().map(|slot| slot.count).sum::<u32>() == 0 {
            return Err(ServiceError::internal(format!(
                "the engine `{}` declares no pass input or no slot",
                config.engine
            )));
        }
        let digest = identity_digest(&identity);
        let pool = Arc::new(Mutex::new(SlotPool::new(&limits)));
        let cap = store.lock().expect("the store lock is poisoned").interval_copies();
        let intervals = IntervalPolicy::from_limits(&limits, cap)
            .map_err(|error| {
                ServiceError::internal(format!(
                    "the engine `{}` declares a checkpoint grain that the scheduler cannot use: {error:?}; declare a \
                     grain above 0, and `segments_exact` with it (spec 6.13)",
                    config.engine
                ))
            })?
            .map(|policy| Mutex::new(IntervalCopies::new(policy)));
        let root = root_recipe(&digest, b"");
        // The worker binds the vectors of a job before its first pass, in a copy quantum. A pass of an engine with
        // stages can be in flight then (engine-abi D1), so such an engine with `control` is not built.
        if limits.control.is_some() && limits.capabilities.contains(&Capability::Stages) {
            return Err(ServiceError::internal(format!(
                "the engine `{}` declares control and stages; the control table of an engine with stages is not \
                 built",
                config.engine
            )));
        }
        let control = limits
            .control
            .map(|limit| Arc::new(Mutex::new(ControlTable::new(limit))));
        let shared = Arc::new(Shared {
            in_flight: in_flight::InFlight::default(),
            control,
            root,
            intervals,
            ports: ports.clone(),
            store,
            engine_index: index,
            engine_name: config.engine.clone(),
            identity: digest,
            // An engine with a feed rule gets passes of its block from the start of each span (spec 6.14).
            chunk: limits
                .feed
                .map_or(limits.max_pass_inputs as usize, |feed| feed.block as usize),
            vocab: family.vocab_size(),
            limits: Arc::new(limits),
            pool,
            clock,
        });
        // The drafts of the served model start from the prior (engine-abi "Drafts").
        let drafts = (shared.limits.drafts.is_some() && shared.limits.capabilities.contains(&Capability::Drafts))
            .then(|| Arc::new(Mutex::new(drafts::DraftStats::new())));
        let service = Self {
            ports,
            family,
            group,
            index,
            shared,
            root,
            identity,
            specs: files.specs,
            pins: files.pins,
            records: files.records,
            config,
            objects: OnceLock::new(),
            output_codes: Arc::new(CodesBook::default()),
            drafts,
        };
        // A family that speaks reads the codes of this service's outputs for an assistant audio part (spec 11.11).
        if service.config.speech.is_some() {
            let codes: Arc<dyn nagaya_model::family::OutputCodes> = Arc::clone(&service.output_codes) as _;
            service.family.read_codes(codes);
        }
        service.settle_pins()?;
        Ok(service)
    }

    /// The full 64-hex-character BLAKE3 digest of the engine identity (spec 12.1).
    pub fn identity_digest_hex(&self) -> String {
        self.shared.identity.iter().map(|byte| format!("{byte:02x}")).collect()
    }

    /// Total number of slots declared by the engine, at least 1.
    pub fn total_slots(&self) -> usize {
        self.shared
            .limits
            .slots
            .iter()
            .map(|slot| slot.count as usize)
            .sum::<usize>()
            .max(1)
    }

    /// The identity fields that a number depends on, with no spec (nagaya-api "Identity, limits, capabilities").
    ///
    /// The weight hash is the checkpoint digest (spec 12.2). The template is the template id of the family (spec
    /// 11.3a). The engine is `nagaya:` and the first 16 hex digits of the identity digest. The digest covers each
    /// field of the engine identity, its `numbers` too (spec 6.2, 12.1).
    pub fn identity(&self) -> DecisionIdentity {
        let digest: String = self.shared.identity[..8]
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect();
        DecisionIdentity {
            model: self.config.model.clone(),
            weight_hash: self.identity.checkpoint_digest.clone(),
            tokenizer_hash: self.identity.tokenizer_hash.clone(),
            template: self.family.template_id().to_owned(),
            engine: format!("nagaya:{digest}"),
            spec_id: None,
        }
    }

    /// Read the object parts of requests from this store (spec 6.15). The council gives each text service the store of
    /// the process.
    pub fn with_objects(self, objects: Arc<Mutex<nagaya_store::objects::ObjectStore>>) -> Self {
        self.serve_objects(objects);
        self
    }

    /// The served model: the `model` of the council identity.
    pub fn model(&self) -> &str {
        &self.config.model
    }

    /// Find the control vectors of contexts in these objects (spec 6.15). A second call keeps the first store.
    pub fn serve_objects(&self, objects: Arc<Mutex<nagaya_store::objects::ObjectStore>>) {
        let _ = self.objects.set(objects);
    }

    /// True when the served model takes control lists and makes control vectors: its engine declares `control` and
    /// the tap `residual`, and the process has an object store for the vectors (spec 11.12).
    pub fn controls(&self) -> bool {
        let limits = &self.shared.limits;
        limits.control.is_some()
            && limits.taps.iter().any(|tap| tap.name == build::RESIDUAL_TAP)
            && self.objects.get().is_some()
    }

    /// The layer loops of the engine, when it declares `layer_loops` (spec 11.16).
    pub fn layer_loops(&self) -> Option<&nagaya_abi::LayerLoopLimit> {
        self.shared.limits.layer_loops.as_ref()
    }

    /// The counts of cycles of the engine, when it declares `cycles` (spec 11.17).
    pub fn cycles(&self) -> Option<&CyclesLimit> {
        self.shared.limits.cycles.as_ref()
    }

    /// Check the control list of a context, and give its root recipe and the job's list (spec 11.12, nagaya-api "Control
    /// vectors"). `at` names the context in a request with several, such as `contexts[1].`, or is empty. A plain context
    /// gets the plain root.
    pub(crate) fn steer(&self, context: &Context, at: &str) -> Result<Steer, ServiceError> {
        let layer_loop = self.layer_loop(context);
        let cycles = self.cycles_of(context, at)?;
        let counted = cycles_in_recipe(self.cycles(), cycles);
        if context.control.is_empty() {
            return Ok(Steer {
                root: root_recipe_with_lab(&self.shared.identity, b"", &[], layer_loop, counted),
                control: None,
                layer_loop,
                cycles,
            });
        }
        let (Some(limit), Some(table), true) = (self.shared.limits.control, &self.shared.control, self.controls())
        else {
            return Err(Invalid::param(
                format!("{at}control"),
                format!(
                    "nothing ran: {} does not declare control_vectors; send no control",
                    self.config.model
                ),
            )
            .into());
        };
        let mut lookup = |id: &ContentId| self.object(id);
        let fit = Fit {
            weight_hash: &self.identity.checkpoint_digest,
            limit,
        };
        let checked = control::check(&context.control, at, &fit, &mut lookup)?;
        let root = root_recipe_with_lab(&self.shared.identity, b"", &checked.entries, layer_loop, counted);
        let vectors: Vec<ContentId> = checked.vectors.iter().map(|(id, _)| *id).collect();
        let claim = ControlTable::claim(table, &vectors);
        Ok(Steer {
            root,
            control: Some(JobControl { checked, claim }),
            layer_loop,
            cycles,
        })
    }

    /// The count of cycles that a context runs on its engine (spec 11.17): the context's `cycles`, or the default.
    /// `None` for an engine with no cycles, and for a context with a loop: a segment names a loop or cycles, and not
    /// both. The route checked the count against the served model, which copies the limit of the engine. A count on an
    /// engine with no cycles, or a count past `u8`, is a defect of the route here, so it is an internal error and
    /// nothing runs.
    fn cycles_of(&self, context: &Context, at: &str) -> Result<Option<u8>, ServiceError> {
        if context.layer_loop.is_some() && context.cycles.is_none() {
            return Ok(None);
        }
        let Some(limit) = self.cycles() else {
            return match context.cycles {
                None => Ok(None),
                Some(count) => Err(ServiceError::internal(format!(
                    "the route passed {at}cycles {count} to {}, which does not declare cycles; nothing ran",
                    self.config.model
                ))),
            };
        };
        // The engine checks the count against its limit before each pass.
        let count = context.cycles.map(u8::try_from).transpose().map_err(|_| {
            ServiceError::internal(format!(
                "the route passed {at}cycles above {}, the most of {}; nothing ran",
                limit.max, self.config.model
            ))
        })?;
        let count = limit.resolve(count);
        Ok(Some(count))
    }

    /// The layer loop of a context for its engine (spec 11.16). The route checked the loop against the served model,
    /// which copies the limit of the engine, and the engine checks it again before a pass.
    fn layer_loop(&self, context: &Context) -> Option<LayerLoop> {
        context.layer_loop.map(|lp| LayerLoop {
            start: lp.start,
            end: lp.end,
            count: lp.count,
        })
    }

    /// The media type and the bytes of a held object, or `None` when the process holds no such object or has no object
    /// store (spec 6.15).
    pub(crate) fn object(&self, id: &ContentId) -> Result<Option<(String, Vec<u8>)>, ServiceError> {
        let Some(objects) = self.objects.get() else {
            return Ok(None);
        };
        let mut objects = objects.lock().expect("the object store lock is poisoned");
        let found = objects
            .get(id, objects_now())
            .map_err(|error| ServiceError::internal(format!("cannot read the object {}: {error}", id.hex())))?;
        let Some(found) = found else {
            return Ok(None);
        };
        let bytes = std::fs::read(&found.path)
            .map_err(|error| ServiceError::internal(format!("cannot read `{}`: {error}", found.path.display())))?;
        Ok(Some((found.mime, bytes)))
    }

    /// The media types that the service reads: those of the family when the engine takes tokens and rows, and a
    /// cartridge where the service mounts one (`supports_cartridges`). An engine of tokens only has no tower: the family would prepare rows that the engine
    /// refuses, and a refused pass stops the process (spec 8.5). So that service reads text only, its identity lists
    /// no media type, and a media part is a 400 before any pass (the GB10 Inkling 2 engine until its tower).
    pub fn media_inputs(&self) -> Vec<String> {
        // `rows` is rows with no tokens (audio rows, latents): a media span needs its placeholder tokens, so the
        // council gives media only to an engine of `tokens+rows` (engine-abi D2).
        let mut inputs = match self.shared.limits.inputs {
            nagaya_abi::Inputs::Tokens | nagaya_abi::Inputs::Rows => Vec::new(),
            nagaya_abi::Inputs::TokensAndRows => self.family.media_inputs(),
        };
        if self.supports_cartridges() {
            inputs.push(nagaya_api::objects::CARTRIDGE_MIME.to_owned());
        }
        inputs
    }

    /// The family library of the served model. The text routes under `/v1/nagaya` use it (spec 11.4b).
    pub fn family(&self) -> &dyn Family {
        &*self.family
    }

    /// The calibration and the rate of the drafts of the served model, when its engine declares `drafts`.
    pub fn draft_stats(&self) -> Option<drafts::DraftStats> {
        self.drafts
            .as_ref()
            .map(|stats| stats.lock().expect("the lock of the draft stats is poisoned").clone())
    }

    /// The config of the service: its limits and its defaults.
    pub fn config(&self) -> &ServiceConfig {
        &self.config
    }

    /// The state of the engine of the service (spec 3.3). The service attached to an engine of the profile, so the
    /// engine has a state.
    pub fn engine_state(&self) -> nagaya_telemetry::EngineState {
        self.ports
            .engine_state(&self.config.engine)
            .unwrap_or_else(|| panic!("engine `{}` of the service has no state", self.config.engine))
    }

    /// What one token of a snapshot costs, in bytes: one row of each cells part (nagaya-api "Identity, limits,
    /// capabilities").
    pub fn snapshot_bytes(&self) -> u64 {
        self.shared
            .limits
            .parts
            .iter()
            .filter(|part| part.kind == nagaya_abi::PartKind::Cells)
            .map(|part| part.dtype.element_bytes() * part.shape.iter().product::<u64>())
            .sum()
    }

    /// The number of slots that no build uses.
    pub fn free_slots(&self) -> usize {
        self.shared.pool.lock().expect("the slot pool lock is poisoned").free()
    }

    fn now(&self) -> u64 {
        (self.shared.clock)()
    }

    fn store(&self) -> std::sync::MutexGuard<'_, Store> {
        self.shared.store.lock().expect("the store lock is poisoned")
    }

    // ---- builds

    /// Build a context (nagaya-api "Contexts"): render it, start from the longest held prefix, feed the rest, and hold a
    /// snapshot at each boundary. A dry run renders and looks up, and feeds and holds nothing.
    ///
    /// An open message builds only as a dry run (nagaya-api "Continuations"). The dry run looks up the build plan of a
    /// continuation: the context before the open message. Its `head` names the recipe of the open rendering, which
    /// the store never holds.
    pub fn build(&self, context: &Context, dry_run: bool, schedule: Schedule) -> Result<Built, ServiceError> {
        let read = self.check_objects(&nagaya_api::objects::objects_of(&context.messages))?;
        if context.open().is_some() && !dry_run {
            return Err(Invalid::param(
                "continue",
                "nothing was built: a build reads an open message only with dry_run: true; send dry_run: true to test \
                 a continuation, or send it to a generation",
            )
            .into());
        }
        let (rendering, mounts) = self.render_cartridges(context, false)?;
        if rendering.end > self.config.context_tokens {
            return Err(ServiceError::past_context(rendering.end, self.config.context_tokens));
        }
        let steer = self.steer(context, "")?;
        let root = steer.root;
        let rendering_end = rendering.end;
        let head_recipe = boundary_recipes(root, &rendering)?
            .last()
            .expect("a rendering has a boundary")
            .recipe;
        let open = context.open().is_some();
        let open_rendering = rendering.clone();
        let rendering = match open {
            true => self.open_plan(
                context,
                &rendering,
                &mounts.iter().map(|mount| mount.count).collect::<Vec<_>>(),
            )?,
            false => rendering,
        };
        let recipes = plan_recipes(root, &rendering)?;
        let tokens: Arc<[u32]> = rendering.tokens[..rendering.end].into();
        let (cuts, extension) = match open {
            true => {
                let starts = self.starts(root, context, &open_rendering.tokens, &rendering)?;
                (starts.cuts, starts.extension)
            }
            false => (self.cuts(root, context, &rendering)?, None),
        };
        let (outcome, cartridge) = if dry_run {
            let (tx, rx) = mpsc::channel();
            // A continuation's slot holds all its open rendering, and a dry run reports what the generation would.
            let room = if open {
                open_rendering.tokens.len()
            } else {
                tokens.len()
            };
            let body = LookupBody::new(Arc::clone(&self.shared), recipes.clone(), Arc::clone(&tokens), room, tx)
                .root(root)
                .media(rendering.media.clone())
                .cuts(cuts)
                .extension(extension);
            submit(
                &self.ports,
                (self.group, self.index),
                schedule,
                None,
                nagaya_abi::Kind::Read,
                Box::new(body),
            )?;
            let outcome = wait(&rx)?;
            let usage = cartridges::usage(&mounts, outcome.kept);
            (outcome, usage)
        } else {
            let media = self.media_rows(&rendering)?;
            let shared = Arc::clone(&self.shared);
            let (control, layer_loop, cycles) = (steer.control, steer.layer_loop, steer.cycles);
            let job = |tx| {
                BuildBody::new(shared, tokens, recipes.clone(), tx)
                    .media(media)
                    .cartridges(mounts)
                    .cuts(cuts)
                    .control(root, control, layer_loop, cycles)
            };
            let _claim = self.claim(&recipes);
            let outcome = self.run_context(job, schedule, None)?.outcome;
            let usage = outcome.cartridge.clone();
            (outcome, usage)
        };
        let prompt = rendering_end as u64;
        let kept = outcome.kept as u64 + cartridge.as_ref().map_or(0, |usage| usage.mounted);
        let usage = Usage {
            prompt,
            kept,
            fed: prompt - kept,
            completion: 0,
            reasoning: 0,
            media: read,
        };
        let snapshots = if dry_run {
            Vec::new()
        } else {
            self.infos(&held_boundaries(&outcome))
        };
        Ok(Built {
            cartridge,
            context: match dry_run {
                true => None,
                false => Some(self.hold_record(context)?),
            },
            head_recipe,
            // The store can evict the head before the list is read. A build names only a head that it lists.
            head: match open {
                true => None,
                false => outcome
                    .held
                    .last()
                    .copied()
                    .flatten()
                    .map(|id| snapshot_id(&id))
                    .filter(|head| dry_run || snapshots.iter().any(|snapshot| snapshot.id == *head)),
            },
            from: outcome.from.map(|id| snapshot_id(&id)),
            usage,
            snapshots,
        })
    }

    /// The build plan of an open context (nagaya-api "Continuations", spec 11.3c): the rendering of the context before its
    /// open message. `rendering` is the rendering of the open context.
    /// `lengths` are the positions of the context's cartridges, in order. The open message is an assistant message, so
    /// each cartridge sits before it, and the context before the open message renders them the same way: the plain
    /// render of a cartridge part has no artifact to size it, and refuses.
    pub(crate) fn open_plan(
        &self,
        context: &Context,
        rendering: &Rendering,
        lengths: &[usize],
    ) -> Result<Rendering, ServiceError> {
        let mut before = context.clone();
        before.messages.pop();
        let before = match before.messages.is_empty() {
            true => Rendering {
                tokens: Vec::new(),
                end: 0,
                boundaries: Vec::new(),
                control_text: Vec::new(),
                media: Vec::new(),
            },
            false if lengths.is_empty() => self.family.render(&before, false)?,
            false => self.family.render_cartridges(&before, false, lengths)?,
        };
        Ok(nagaya_model::continuation::open_plan(rendering, &before)?)
    }

    /// The cuts of a context that has no open message (see [`Service::starts`]). `root` is the root recipe of the
    /// context.
    fn cuts(&self, root: RecipeId, context: &Context, rendering: &Rendering) -> Result<Vec<Cut>, ServiceError> {
        Ok(self
            .starts(root, context, &rendering.tokens[..rendering.end], rendering)?
            .cuts)
    }

    /// The decoded head where a job of `context` may start, from the head notes of its records (spec 6.14, "The
    /// search"). It gives the seals of the state of the head, with their recipes, and the last one is the head.
    ///
    /// The search reads the record of the prefix that ends at each `assistant` message, from the last one down, at
    /// most [`HEAD_SEARCH`] of them. It stops at the first record with a note. The recipe of the note must be the
    /// recipe that its seals give with `tokens`, the tokens of this context. Thus the rendering starts with the
    /// tokens of the head. `limit` is the highest position where the job may start.
    fn noted_head(
        &self,
        root: RecipeId,
        context: &Context,
        tokens: &[u32],
        media: &[nagaya_model::family::MediaSpan],
        limit: usize,
    ) -> Result<Option<Vec<(Seal, RecipeId)>>, ServiceError> {
        if self.shared.limits.feed.is_none() {
            return Ok(None);
        }
        let replies = (0..context.messages.len())
            .rev()
            .filter(|index| context.messages[*index].role == nagaya_api::message::Role::Assistant)
            .take(HEAD_SEARCH);
        for index in replies {
            let mut prefix = context.clone();
            prefix.messages.truncate(index + 1);
            // The record of a closed reply marks it (nagaya-api `with_reply`). An open reply is the record as it is.
            if !prefix.messages[index].open {
                prefix.messages[index].snap = true;
            }
            let id = nagaya_api::context_id(&prefix);
            let note = self
                .records
                .lock()
                .expect("the record lock is poisoned")
                .head(id.as_str())?;
            let Some(note) = note else {
                continue;
            };
            let seals: Vec<Seal> = note
                .seals
                .iter()
                .map(|seal| Seal {
                    tokens: seal.tokens,
                    prompt: seal.prompt,
                })
                .collect();
            let head = seals
                .last()
                .is_some_and(|head| head.tokens == note.tokens && head.prompt.is_some());
            if !head || note.tokens > limit {
                return Ok(None);
            }
            let Some(recipes) = seal_recipes(root, tokens, media, &seals)? else {
                return Ok(None);
            };
            if recipes.last() != Some(&note.recipe) {
                tracing::debug!(
                    "the decoded head of the context record {id} is a miss: this rendering does not start with its \
                     tokens"
                );
                return Ok(None);
            }
            return Ok(Some(seals.into_iter().zip(recipes).collect()));
        }
        Ok(None)
    }

    /// The held snapshots where a job may start, other than the plain boundaries of its plan (spec 11.3c).
    ///
    /// The store may hold a snapshot whose chain of seals differs from the plan's: at the unmarked end of a message,
    /// at the head of a cut reply, or after such a cut. The search follows the store's index by `chains_from` from
    /// the root. From each seal, it goes to the next boundary of the plan, and to each held entry that chains from
    /// the seal and whose recipe the context's `tokens` give. Thus it reads only the entries that chain from this
    /// context, and it renders nothing.
    ///
    /// `tokens` are the context's tokens: the plan's, or for an open context all the open rendering. A held entry at
    /// or before the end of the plan is a cut, with the seals of its chain inserted among the plan's boundaries. For
    /// an open context, the longest held entry after the plan, at most one token before the end, is the extension.
    fn starts(
        &self,
        root: RecipeId,
        context: &Context,
        tokens: &[u32],
        plan: &Rendering,
    ) -> Result<Starts, ServiceError> {
        let open = context.open().is_some();
        let limit = if open || tokens.len() > plan.end {
            tokens.len().saturating_sub(1)
        } else {
            plan.end
        };
        // The message of a seal that is not a boundary: the message of the next boundary, or the open message.
        let message_at = |position: usize| {
            plan.boundaries
                .iter()
                .find(|boundary| boundary.tokens >= position)
                .map_or(context.messages.len() - 1, |boundary| boundary.message)
        };
        struct Node {
            recipe: RecipeId,
            at: usize,
            path: Vec<BoundaryRecipe>,
        }
        let mut stack = vec![Node {
            recipe: root,
            at: 0,
            path: Vec::new(),
        }];
        let mut seen: std::collections::BTreeSet<RecipeId> = std::collections::BTreeSet::new();
        let mut found: Vec<Node> = Vec::new();
        let store = self.store();
        while let Some(node) = stack.pop() {
            let next = plan.boundaries.iter().find(|boundary| boundary.tokens > node.at);
            let ceiling = next.map_or(limit, |boundary| boundary.tokens.min(limit));
            if let Some(next) = next {
                let recipe = range_recipe(&node.recipe, tokens, &plan.media, node.at, next.tokens)?;
                if seen.insert(recipe) {
                    stack.push(Node {
                        recipe,
                        at: next.tokens,
                        path: node.path.clone(),
                    });
                }
            }
            for entry in store.chained_from(&node.recipe) {
                let usable = entry.state == EntryState::Live
                    && entry.reason != nagaya_store::Reason::Interval
                    && entry.engine == self.shared.engine_name
                    && entry.identity == self.shared.identity;
                let Some(at) = entry.coverage.iter().map(|span| span.end).max().map(|end| end as usize) else {
                    continue;
                };
                if !usable || at <= node.at || at > ceiling {
                    continue;
                }
                if range_recipe(&node.recipe, tokens, &plan.media, node.at, at)? != entry.recipe {
                    continue;
                }
                let mut path = node.path.clone();
                if plan.boundaries.iter().all(|boundary| boundary.tokens != at) {
                    path.push(BoundaryRecipe {
                        boundary: Boundary {
                            message: message_at(at),
                            tokens: at,
                        },
                        recipe: entry.recipe,
                    });
                }
                if !path.is_empty() {
                    found.push(Node {
                        recipe: entry.recipe,
                        at,
                        path: path.clone(),
                    });
                }
                if seen.insert(entry.recipe) {
                    stack.push(Node {
                        recipe: entry.recipe,
                        at,
                        path,
                    });
                }
            }
        }
        drop(store);
        let chain = |seals: &[BoundaryRecipe]| -> Result<Vec<BoundaryRecipe>, ServiceError> {
            if plan.boundaries.is_empty() {
                return Ok(Vec::new());
            }
            let inserted: Vec<Boundary> = seals.iter().map(|seal| seal.boundary).collect();
            Ok(recipes_with_cuts(root, plan, &inserted)?)
        };
        let mut cuts: Vec<Cut> = Vec::new();
        let mut extension: Option<build::Extension> = None;
        for node in found {
            if node.at > plan.end {
                if extension
                    .as_ref()
                    .is_some_and(|e| e.seals.last().is_some_and(|s| s.boundary.tokens >= node.at))
                {
                    continue;
                }
                let (inside, after): (Vec<BoundaryRecipe>, Vec<BoundaryRecipe>) =
                    node.path.iter().partition(|seal| seal.boundary.tokens <= plan.end);
                extension = Some(build::Extension {
                    tokens: tokens[plan.end..node.at].to_vec(),
                    chain: chain(&inside)?,
                    seals: after,
                });
                continue;
            }
            if cuts.iter().any(|(cut, _)| cut.tokens == node.at) {
                continue;
            }
            let recipes = chain(&node.path)?;
            let Some(cut) = recipes.iter().find(|recipe| recipe.boundary.tokens == node.at) else {
                continue;
            };
            if cut.recipe != node.recipe {
                return Err(ServiceError::internal(format!(
                    "the chain of a held snapshot at token {} does not give its recipe",
                    node.at
                )));
            }
            cuts.push((cut.boundary, recipes));
        }
        // The decoded head of a record of this context (spec 6.14). The index of `chains_from` does not find it:
        // its recipe is not the recipe of a range.
        let mut decoded = BTreeMap::new();
        if let Some(seals) = self.noted_head(root, context, tokens, &plan.media, limit)? {
            let (head, _) = *seals.last().expect("a noted head has its own seal");
            let mut chain: Vec<BoundaryRecipe> = Vec::with_capacity(seals.len());
            for (seal, recipe) in &seals {
                let boundary = plan
                    .boundaries
                    .iter()
                    .find(|boundary| boundary.tokens == seal.tokens)
                    .copied()
                    .unwrap_or(Boundary {
                        message: message_at(seal.tokens),
                        tokens: seal.tokens,
                    });
                chain.push(BoundaryRecipe {
                    boundary,
                    recipe: *recipe,
                });
                if let Some(prompt) = seal.prompt {
                    decoded.insert(*recipe, prompt);
                }
            }
            if head.tokens > plan.end {
                // The head of a cut reply, inside the open text. The longest held seal wins in the job.
                let longer = extension
                    .as_ref()
                    .and_then(|extension| extension.seals.last())
                    .is_some_and(|seal| seal.boundary.tokens > head.tokens);
                if !longer {
                    let (inside, after): (Vec<BoundaryRecipe>, Vec<BoundaryRecipe>) =
                        chain.iter().partition(|seal| seal.boundary.tokens <= plan.end);
                    extension = Some(build::Extension {
                        tokens: tokens[plan.end..head.tokens].to_vec(),
                        chain: inside,
                        seals: after,
                    });
                }
            } else {
                // Each boundary after the head chains from the head, as a new span (spec 6.14).
                let cut = chain.last().expect("a noted head has its own seal").boundary;
                let (mut previous, mut at) = (chain[chain.len() - 1].recipe, cut.tokens);
                for boundary in plan.boundaries.iter().filter(|boundary| boundary.tokens > head.tokens) {
                    let recipe = range_recipe(&previous, tokens, &plan.media, at, boundary.tokens)?;
                    chain.push(BoundaryRecipe {
                        boundary: *boundary,
                        recipe,
                    });
                    (previous, at) = (recipe, boundary.tokens);
                }
                // The decoded head goes before a cut of the index at the same position.
                cuts.insert(0, (cut, chain));
            }
        }
        cuts.sort_by_key(|(cut, _)| std::cmp::Reverse(cut.tokens));
        Ok(Starts {
            cuts,
            extension,
            decoded,
        })
    }

    /// Wait for each boundary of `recipes` that a job in flight will hold, and claim those that the store does not
    /// hold (nagaya-api "Requests in flight share a prefix"). The wait is on the call thread, before the request takes a
    /// charge or a slot. The claim lives as long as the job of the request.
    pub(crate) fn claim(&self, recipes: &[nagaya_model::build::BoundaryRecipe]) -> in_flight::Claim<'_> {
        let recipes: Vec<RecipeId> = recipes.iter().map(|boundary| boundary.recipe).collect();
        self.shared.in_flight.enter(&recipes, |recipe| {
            let store = self.store();
            store
                .entries()
                .values()
                .any(|entry| entry.recipe == *recipe && entry.state == nagaya_store::EntryState::Live)
        })
    }

    /// Run a context job with the ledger charge of its context, and wait for its result (spec 4.2).
    fn run_context<T: Then>(
        &self,
        job: impl FnOnce(Sender<Result<Finished<T>, ServiceError>>) -> ContextBody<T>,
        schedule: Schedule,
        deadline: Option<Instant>,
    ) -> Result<Finished<T>, ServiceError> {
        let charge = Charge::take(&self.ports, &self.config.engine)?;
        let (tx, rx) = mpsc::channel();
        let result = submit(
            &self.ports,
            (self.group, self.index),
            schedule,
            deadline,
            nagaya_abi::Kind::Copy,
            Box::new(job(tx)),
        )
        .and_then(|()| rx.recv().map_err(|_| ServiceError::Cancelled)?);
        charge.release()?;
        result
    }

    /// The snapshots that the store holds at boundaries, as a response lists them. A boundary whose entry eviction
    /// removed is not in the list (spec 11.3c).
    fn infos(&self, held: &[(nagaya_model::family::Boundary, ContentId)]) -> Vec<SnapshotInfo> {
        let store = self.store();
        held.iter()
            .filter_map(|(boundary, id)| {
                let entry = store.entries().get(id)?;
                Some(SnapshotInfo {
                    id: snapshot_id(id),
                    message: boundary.message as u64,
                    tokens: boundary.tokens as u64,
                    tier: Some(snapshot_tier(entry.tier)),
                    bytes: Some(entry.size),
                })
            })
            .collect()
    }

    // ---- snapshots and pins

    /// A held snapshot: its served model, tokens, tier, size and the owners that pin it (nagaya-api "Snapshots and pins").
    pub fn snapshot(&self, id: &SnapshotId) -> Result<SnapshotDetail, ServiceError> {
        let now = self.now();
        // Lock order: the pins, then the store (see the field `pins`). One store guard covers the check and the read,
        // so an eviction cannot fall between them.
        let book = self.pins.lock().expect("the pin book lock is poisoned");
        let store = self.store();
        let not_held = || ServiceError::NotFound(format!("no snapshot {id} is held: build the context to hold it"));
        let content = id
            .as_str()
            .strip_prefix("blake3:")
            .and_then(|hex| ContentId::from_hex(hex).ok())
            .filter(|content| self.is_ours(&store, content))
            .ok_or_else(not_held)?;
        let entry = store.entries().get(&content).ok_or_else(not_held)?;
        let tokens = entry.coverage.iter().map(|part| part.end).max().unwrap_or(0);
        let pins = store
            .pins()
            .get(&content)
            .map(|pins| {
                pins.iter()
                    .filter(|pin| pin.expires_ms > now)
                    .filter_map(|pin| {
                        book.name_of(pin.owner).map(|owner| PinOwner {
                            owner: owner.to_owned(),
                            expires_in_s: (pin.expires_ms - now).div_ceil(1000),
                        })
                    })
                    .collect()
            })
            .unwrap_or_default();
        // A peer's snapshot names the peer's served model.
        let model = self
            .config
            .peers
            .iter()
            .find(|(peer, _)| *peer == entry.engine)
            .map_or(&self.config.model, |(_, model)| model)
            .clone();
        Ok(SnapshotDetail {
            id: id.clone(),
            model,
            tokens,
            tier: snapshot_tier(entry.tier),
            bytes: Some(entry.size),
            pins,
        })
    }

    /// True when the store holds a live entry that this engine or a peer made.
    fn is_ours(&self, store: &Store, content: &ContentId) -> bool {
        store.entries().get(content).is_some_and(|entry| {
            entry.state == EntryState::Live
                && (entry.engine == self.config.engine
                    || self.config.peers.iter().any(|(peer, _)| *peer == entry.engine))
        })
    }

    /// The bytes of the entries that pins keep: the entries, and the parents that they are built on.
    fn pinned_bytes(store: &Store, ids: impl IntoIterator<Item = ContentId>) -> u64 {
        let mut seen = std::collections::BTreeSet::new();
        for id in ids {
            let mut at = Some(id);
            while let Some(current) = at {
                if !seen.insert(current) {
                    break;
                }
                at = store.entries().get(&current).and_then(|entry| entry.parent);
            }
        }
        seen.iter()
            .filter_map(|id| store.entries().get(id))
            .map(|entry| entry.size)
            .sum()
    }

    /// Check each object that a request names by the rules 1 to 4 of nagaya-api "Contexts", in that order. The first rule that
    /// fails gives the error, which names the part. Rule 2 reads the media types of the family, so a text family
    /// refuses each object part with a `400`. Rule 4 is a `404`. The result counts each distinct object once, for
    /// `usage.media.read`, and it is `None` when the request names no object.
    pub(crate) fn check_objects(&self, objects: &[nagaya_api::objects::Named]) -> Result<MediaRead, ServiceError> {
        let none = std::collections::BTreeSet::new();
        self.check_objects_with_ephemeral(objects, &none)
    }

    /// Check objects as [`Self::check_objects`] does, accepting `(id, mime)` pairs listed in `ephemeral` in memory
    /// without looking them up in the object store (spec 11.20).
    pub(crate) fn check_objects_with_ephemeral(
        &self,
        objects: &[nagaya_api::objects::Named],
        ephemeral: &std::collections::BTreeSet<(String, String)>,
    ) -> Result<MediaRead, ServiceError> {
        let inputs = self.media_inputs();
        let mut read: std::collections::BTreeMap<String, u64> = std::collections::BTreeMap::new();
        for named in objects {
            let (at, object) = (&named.at, &named.object);
            object.check(at)?;
            if !inputs
                .iter()
                .any(|pattern| nagaya_api::identity::mime_matches(pattern, &object.mime))
            {
                let reads = match inputs.is_empty() {
                    true => "text only".to_owned(),
                    false => format!("text and {}", inputs.join(", ")),
                };
                return Err(Invalid::param(
                    at.clone(),
                    format!(
                        "nothing ran: {at} is {} of media type {}, and {} reads {reads}",
                        object.id, object.mime, self.config.model
                    ),
                )
                .into());
            }
            if ephemeral.contains(&(object.id.clone(), object.mime.clone())) {
                read.entry(object.id.clone()).or_insert(0);
                continue;
            }
            let id = ContentId::from_hex(object.id.trim_start_matches("blake3:"))
                .map_err(|_| ServiceError::internal("rule 1 checked the content id of each part"))?;
            let held = self.objects.get().and_then(|store| {
                let store = store.lock().expect("the object store lock is poisoned");
                store.mime_of(&id).map(str::to_owned).zip(store.bytes_of(&id))
            });
            let Some((mime, bytes)) = held else {
                return Err(ServiceError::NotHeld {
                    message: format!(
                        "nothing ran: {at} is {}, which the server does not hold; PUT it, then send the request again",
                        object.id
                    ),
                    param: at.clone(),
                });
            };
            if mime != object.mime {
                return Err(Invalid::param(
                    at.clone(),
                    format!(
                        "nothing ran: {at} is {} of media type {}, but it was put as {mime}; name it as {mime}, or PUT \
                         it again as {}",
                        object.id, object.mime, object.mime
                    ),
                )
                .into());
            }
            read.insert(object.id.clone(), bytes);
        }
        Ok((!read.is_empty()).then(|| nagaya_api::context::MediaUsage {
            read: nagaya_api::context::MediaCount {
                objects: read.len() as u64,
                bytes: read.values().sum(),
                ..Default::default()
            },
            written: Default::default(),
        }))
    }

    /// The input of the engine for each media span of a rendering (spec 11.11). The family prepares the rows before
    /// the job, so no decode runs on the group thread.
    pub(crate) fn media_rows(&self, rendering: &Rendering) -> Result<Arc<[MediaInput]>, ServiceError> {
        if rendering.media.is_empty() {
            return Ok(Arc::from(Vec::new()));
        }
        if rendering
            .media
            .iter()
            .any(|span| span.mime == nagaya_api::objects::CARTRIDGE_MIME)
        {
            let mut plain = rendering.clone();
            plain
                .media
                .retain(|span| span.mime != nagaya_api::objects::CARTRIDGE_MIME);
            return Ok(self.family.media_rows(&plain)?.into());
        }
        Ok(self.family.media_rows(rendering)?.into())
    }

    /// The objects of each context of a request with several, named `contexts[k].messages[i].content[j]`.
    pub(crate) fn objects_in(contexts: &[Context]) -> Vec<nagaya_api::objects::Named> {
        contexts
            .iter()
            .enumerate()
            .flat_map(|(k, c)| {
                nagaya_api::objects::objects_of(&c.messages)
                    .into_iter()
                    .map(move |named| nagaya_api::objects::Named {
                        at: format!("contexts[{k}].{}", named.at),
                        ..named
                    })
            })
            .collect()
    }

    /// Replace the pins of an owner (nagaya-api "Snapshots and pins"). A snapshot that the store does not hold reports
    /// `held: false` and pins nothing. So does an interval copy. A set past `pin_bytes` pins nothing and is `too_large`.
    /// A context record that the server does not hold reports `held: false` too. A record costs no `pin_bytes`.
    pub fn put_pins(&self, owner: &str, put: &PinsPut) -> Result<PinsPutResult, ServiceError> {
        validate_owner(owner)?;
        put.validate()?;
        let now = self.now();
        let expires_ms = now + put.ttl_s * 1000;
        let key = owner_key(owner);
        let mut book = self.pins.lock().expect("the pin book lock is poisoned");
        let mut store = self.store();
        let mut report = Vec::with_capacity(put.snapshots.len());
        let mut wanted: Vec<ContentId> = Vec::new();
        for text in &put.snapshots {
            let content = {
                let hex = text.strip_prefix("blake3:");
                // A client cannot pin an interval copy (spec 6.13). A pin would stop the park and the next copy
                // from removing it.
                hex.and_then(|hex| ContentId::from_hex(hex).ok())
                    .filter(|content| self.is_ours(&store, content))
                    .filter(|content| store.entries()[content].reason != nagaya_store::Reason::Interval)
            };
            report.push(PinHeld {
                id: nagaya_api::SnapshotId::parse(text.clone()).expect("put.validate checked each id"),
                held: content.is_some(),
            });
            if let Some(content) = content
                && !wanted.contains(&content)
            {
                wanted.push(content);
            }
        }
        // The limit counts every pin together: this set, and the live pins of the other owners.
        let others = store
            .pins()
            .iter()
            .filter(|(_, pins)| pins.iter().any(|pin| pin.owner != key && pin.expires_ms > now))
            .map(|(id, _)| *id);
        let total = Self::pinned_bytes(&store, wanted.iter().copied().chain(others));
        if total > self.config.pin_bytes {
            return Err(ServiceError::TooLarge {
                param: "pin_bytes".to_owned(),
                message: format!(
                    "the pins would keep {total} bytes, past the limit of {}; pin fewer snapshots, or drop other pins",
                    self.config.pin_bytes
                ),
            });
        }
        // Each record of the request, and the ones that the server holds, each once (spec 6.17).
        let (contexts, records) = {
            let held = self.records.lock().expect("the record lock is poisoned");
            let mut records: Vec<String> = Vec::new();
            let mut contexts = Vec::with_capacity(put.contexts.len());
            for text in &put.contexts {
                let is_held = held.holds(text);
                contexts.push(RecordHeld {
                    id: ContextId::parse(text.clone()).expect("put.validate checked each id"),
                    held: is_held,
                });
                if is_held && !records.contains(text) {
                    records.push(text.clone());
                }
            }
            (contexts, records)
        };
        let old: Vec<ContentId> = book.get(owner).map(|pins| pins.snapshots.clone()).unwrap_or_default();
        for id in old.iter().filter(|id| !wanted.contains(id)) {
            store
                .unpin(id, key)
                .map_err(|error| ServiceError::internal(format!("cannot drop a pin: {error}")))?;
        }
        for id in &wanted {
            store
                .pin(*id, key, expires_ms, now)
                .map_err(|error| ServiceError::internal(format!("cannot pin a snapshot: {error}")))?;
        }
        let expires_in_s = if wanted.is_empty() && records.is_empty() {
            book.set(owner, None);
            None
        } else {
            book.set(
                owner,
                Some(OwnerPins {
                    snapshots: wanted,
                    contexts: records,
                    expires_ms,
                }),
            );
            Some(put.ttl_s)
        };
        book.save()?;
        Ok(PinsPutResult {
            owner: owner.to_owned(),
            snapshots: report,
            contexts,
            expires_in_s,
        })
    }

    /// The pins of an owner. An owner with no pins, or with pins that ended, is `not_found`.
    pub fn get_pins(&self, owner: &str) -> Result<PinListing, ServiceError> {
        validate_owner(owner)?;
        let now = self.now();
        let book = self.pins.lock().expect("the pin book lock is poisoned");
        match book.get(owner) {
            Some(pins) if pins.expires_ms > now => Ok(PinListing {
                owner: owner.to_owned(),
                snapshots: pins.snapshots.iter().map(snapshot_id).collect(),
                contexts: pins
                    .contexts
                    .iter()
                    .map(|id| ContextId::parse(id.clone()).expect("the book holds whole context ids"))
                    .collect(),
                expires_in_s: (pins.expires_ms - now).div_ceil(1000),
            }),
            _ => Err(ServiceError::NotFound(format!("{owner} pins nothing"))),
        }
    }

    /// Drop the pins of an owner.
    pub fn delete_pins(&self, owner: &str) -> Result<(), ServiceError> {
        validate_owner(owner)?;
        let mut book = self.pins.lock().expect("the pin book lock is poisoned");
        let Some(pins) = book.get(owner).cloned() else {
            return Err(ServiceError::NotFound(format!("{owner} pins nothing")));
        };
        let key = owner_key(owner);
        let mut store = self.store();
        for id in &pins.snapshots {
            store
                .unpin(id, key)
                .map_err(|error| ServiceError::internal(format!("cannot drop a pin: {error}")))?;
        }
        book.set(owner, None);
        book.save()
    }

    /// At attach: drop the owners whose pins ended, and the snapshots that a restart took (spec 6.11). Also forget
    /// each pinned record whose file is gone (spec 6.17).
    fn settle_pins(&self) -> Result<(), ServiceError> {
        let now = self.now();
        let mut book = self.pins.lock().expect("the pin book lock is poisoned");
        let mut store = self.store();
        let records = self.records.lock().expect("the record lock is poisoned");
        let owners: Vec<(String, OwnerPins)> = book.owners().iter().map(|(o, p)| (o.clone(), p.clone())).collect();
        let mut changed = false;
        for (owner, pins) in owners {
            let key = owner_key(&owner);
            let live = pins.expires_ms > now;
            let kept: Vec<ContentId> = pins
                .snapshots
                .iter()
                .copied()
                .filter(|id| live && store.entries().contains_key(id))
                .collect();
            let kept_records: Vec<String> = pins
                .contexts
                .iter()
                .filter(|id| live && records.holds(id))
                .cloned()
                .collect();
            if kept.len() == pins.snapshots.len() && kept_records.len() == pins.contexts.len() {
                continue;
            }
            for id in pins.snapshots.iter().filter(|id| !kept.contains(id)) {
                if store.entries().contains_key(id) {
                    store
                        .unpin(id, key)
                        .map_err(|error| ServiceError::internal(format!("cannot drop a pin: {error}")))?;
                }
            }
            book.set(
                &owner,
                (!kept.is_empty() || !kept_records.is_empty()).then_some(OwnerPins {
                    snapshots: kept,
                    contexts: kept_records,
                    expires_ms: pins.expires_ms,
                }),
            );
            changed = true;
        }
        if changed {
            book.save()?;
        }
        Ok(())
    }

    // ---- context records

    /// Hold the record of a context, and give its id (nagaya-api "Context records", spec 6.17). Past the limit, the
    /// records that no live pin keeps go, the least recently named first.
    ///
    /// The hold keeps the lock of the pin book until its drops end. Thus a `PUT` of pins never pins a record between
    /// the read of the pins and the drops.
    pub fn hold_record(&self, context: &Context) -> Result<ContextId, ServiceError> {
        self.hold_record_with_head(context, None)
    }

    /// Hold the record of a context, as [`Service::hold_record`] does, and keep the note of its decoded head when
    /// there is one (spec 6.17). The hold and the note are under one lock, so no other hold drops the record between
    /// them.
    fn hold_record_with_head(&self, context: &Context, note: Option<HeadNote>) -> Result<ContextId, ServiceError> {
        let now = self.now();
        let book = self.pins.lock().expect("the pin book lock is poisoned");
        let pinned = book.records(now);
        let mut records = self.records.lock().expect("the record lock is poisoned");
        let id = records.hold(context, &pinned)?;
        if let Some(note) = note {
            records.note_head(id.as_str(), &note)?;
        }
        Ok(id)
    }

    /// The context of a held record. An id that the server does not hold is `not_found`.
    pub fn record(&self, id: &ContextId) -> Result<Context, ServiceError> {
        self.records
            .lock()
            .expect("the record lock is poisoned")
            .get(id.as_str())?
            .ok_or_else(|| {
                ServiceError::NotFound(format!(
                    "no context record {id}: send the context whole, which holds its record again"
                ))
            })
    }

    /// The most context records that the server holds when no pin keeps one.
    pub fn context_records(&self) -> usize {
        self.records.lock().expect("the record lock is poisoned").limit()
    }

    /// Make each context of a request body whole (nagaya-api "Context records", spec 11.13). `close` is false only for a
    /// generation, which continues an open message of a parent. A parent that the server does not hold is the 404
    /// that names it.
    pub fn resolve(&self, body: &mut Value, close: bool) -> Result<(), ServiceError> {
        resolve_with(body, close, &mut |id| {
            self.records
                .lock()
                .expect("the record lock is poisoned")
                .get(id.as_str())
        })
    }

    /// Hold the record of a generation's context with its reply after it, and name it in `done.context` (nagaya-api "The
    /// reply in a record").
    pub fn name_reply(&self, context: &Context, done: &mut GenerationDone) -> Result<(), ServiceError> {
        self.name_reply_with_head(context, done, None)
    }

    /// Name the reply, as [`Service::name_reply`] does, and keep the note of the decoded head of the reply with its
    /// record (spec 6.14, "The record names the head").
    pub(crate) fn name_reply_with_head(
        &self,
        context: &Context,
        done: &mut GenerationDone,
        note: Option<HeadNote>,
    ) -> Result<(), ServiceError> {
        done.context = Some(self.hold_record_with_head(&nagaya_api::with_reply(context, done), note)?);
        Ok(())
    }

    // ---- specs

    /// Hold a spec. The same spec gets the same id.
    pub fn hold_spec(&self, spec: Value) -> Result<HeldSpec, ServiceError> {
        self.specs.lock().expect("the spec lock is poisoned").hold(spec)
    }

    /// One held spec.
    pub fn spec(&self, id: &str) -> Result<HeldSpec, ServiceError> {
        self.specs.lock().expect("the spec lock is poisoned").get(id)
    }

    /// The held specs.
    pub fn specs(&self) -> Vec<HeldSpec> {
        self.specs.lock().expect("the spec lock is poisoned").list()
    }

    /// Drop a spec.
    pub fn drop_spec(&self, id: &str) -> Result<(), ServiceError> {
        self.specs.lock().expect("the spec lock is poisoned").drop_spec(id)
    }
}

/// Make each context of a request body whole, with `lookup` as the read of a record (nagaya-api `resolve_request`). A read
/// that fails ends the call with its error.
pub fn resolve_with(
    body: &mut Value,
    close: bool,
    lookup: &mut dyn FnMut(&ContextId) -> Result<Option<Context>, ServiceError>,
) -> Result<(), ServiceError> {
    let failed: std::cell::RefCell<Option<ServiceError>> = std::cell::RefCell::new(None);
    let lookup = std::cell::RefCell::new(lookup);
    let read = |id: &ContextId| match (lookup.borrow_mut())(id) {
        Ok(found) => found,
        Err(error) => {
            failed.borrow_mut().get_or_insert(error);
            None
        }
    };
    let resolved = nagaya_api::resolve_request(body, close, &read);
    if let Some(error) = failed.into_inner() {
        return Err(error);
    }
    resolved.map_err(|unresolved| match unresolved {
        nagaya_api::Unresolved::Invalid(invalid) => ServiceError::Invalid(invalid),
        nagaya_api::Unresolved::NotHeld { param, id } => ServiceError::NotHeld {
            param,
            message: nagaya_api::Unresolved::not_held_message(&id),
        },
    })
}

/// The boundaries of a job's context that the store holds, with their entries. A cut is not a boundary of the context,
/// so it is not in the list.
pub(crate) fn held_boundaries(outcome: &Outcome) -> Vec<(nagaya_model::family::Boundary, ContentId)> {
    outcome
        .recipes
        .iter()
        .zip(&outcome.held)
        .filter(|(recipe, _)| !outcome.inserted.contains(&recipe.boundary))
        .filter_map(|(recipe, id)| Some((recipe.boundary, (*id)?)))
        .collect()
}

/// The recipes of a build plan. A plan with no boundary builds nothing: the job starts on an empty slot.
pub(crate) fn plan_recipes(
    root: nagaya_store::RecipeId,
    plan: &Rendering,
) -> Result<Vec<nagaya_model::build::BoundaryRecipe>, ServiceError> {
    match plan.boundaries.is_empty() {
        true => Ok(Vec::new()),
        false => Ok(boundary_recipes(root, plan)?),
    }
}

/// The time of a use of an object, in milliseconds since the epoch (spec 6.15).
fn objects_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |since| since.as_millis() as u64)
}

/// The snapshot id of a content id (spec 11.1): `blake3:` and the 64 hex digits.
pub fn snapshot_id(id: &ContentId) -> SnapshotId {
    SnapshotId::parse(format!("blake3:{}", id.hex())).expect("a content id makes a valid snapshot id")
}

fn snapshot_tier(tier: Tier) -> SnapshotTier {
    match tier {
        Tier::Host => SnapshotTier::Host,
        Tier::Nvme => SnapshotTier::Disk,
    }
}

fn submit(
    ports: &Ports,
    (group, engine): (usize, usize),
    schedule: Schedule,
    deadline: Option<Instant>,
    first: nagaya_abi::Kind,
    body: Box<dyn JobBody>,
) -> Result<(), ServiceError> {
    ports
        .submit_job(
            group,
            JobSpec {
                class: schedule.class,
                priority: i64::from(schedule.priority),
                deadline,
                first,
                engine,
                body,
            },
        )
        .map_err(|error| match error {
            SubmitError::Stopping | SubmitError::Stopped => ServiceError::Stopping,
            SubmitError::UnknownGroup => ServiceError::internal("the service names a group that does not exist"),
        })
}

fn wait(rx: &Receiver<Result<Outcome, ServiceError>>) -> Result<Outcome, ServiceError> {
    rx.recv().map_err(|_| ServiceError::Cancelled)?
}
