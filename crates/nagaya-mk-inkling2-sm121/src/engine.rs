//! The Inkling 2 engine on one NVIDIA GB10 (`sm_121`) GPU: the `Engine` trait, the parts, the slots and the coverage
//! over the pass of `pass::step` (`cuda` feature; engine-abi "The GB10 Inkling 2 binding").
//!
//! Every check of a call is a rule of `held::Held`, and each check runs before the call changes anything. So a
//! refused call changes nothing of the trunk. One exception touches the drafter only: a pass commits the rows that wait
//! in the tap region (`flush_drafts`) before the steps of the pass that can still refuse it (the build of a list).
//! The commit writes only the drafter's context ring, with the rows that the held record already claims, so a refused
//! pass leaves every part and every output as it was. The engine adds no numeric step: a pass gives the bits of
//! `Pass::run_slot`, or of `Pass::run_verify` for a segment with decode rows (a verify pass of drafts, `drafts`).
//!
//! Errors:
//! - A refused check changes nothing, and the call says `Refused`.
//! - A failed launch poisons its slot. The slot refuses each call that changes it until a clear. A batch of decode rows
//!   (more than one segment) poisons every slot of the batch on a failure after it changed a slot.
//! - A sticky CUDA error (the 700 class) leaves the context of the GPU unusable. The call that met it gives the
//!   poison, and each later call of the engine panics, so that the process restarts (spec 8.5).

use std::collections::BTreeMap;
use std::path::Path;
use std::ptr;
use std::time::Instant;

use nagaya_abi::{
    Coverage, CoverageSpan, DraftError, DraftOut, Drafts, Dtype, Engine, Identity, Limits, Output, PartError, PartId,
    Parts, PassError, PassErrorKind, PassOut, PassStatus, Segment, SlotId, Slots, State, Tap, Tier, WriteResult,
};
use nagaya_mk_cuda::NVCC_VERSION;
use nagaya_mk_cuda::driver::CudaDevice;

use crate::drafter::commit::{Drafter, TapSource, TrunkSource};
use crate::health::{after_open_problem, check_logit_rows, drafter_problem, is_sticky, weights_problem};
use crate::held::{Block, CONV_BYTES, Held, Part, Source, batch_rows, check_values, failure_poisons, zero_conv_slots};
use crate::identity::{self, TextFacts};
use crate::pass::step::{Pass, PassConfig};
use crate::pass::weights::DeviceWeights;
use crate::spec::{self, Config, LOGITS, Model, WEIGHTS_FILE};

mod drafts;

/// The owner of the device, the weights and the pass.
///
/// `Pass<'d>` borrows the device and the weights, and the weights borrow the device. A struct cannot hold a value and
/// its borrow, so the owner puts the device and the weights on the heap and gives the pass the lifetime `'static`.
/// This is sound for these reasons:
/// - Each heap value has one address from `Box::into_raw` until `release`. A move of the owner moves the pointers only.
/// - The pointers are raw, so a move of the owner does not assert that a `Box` is unique.
/// - The fields are private. The pass leaves the owner only as a borrow of `&self` or `&mut self`, so no reference of
///   the pass outlives the owner.
/// - `release` drops the pass first, then the weights, then the device. Each one frees its buffers through the
///   device, so the device must live longest.
struct Owner {
    /// The DFlash2 drafter, when the engine has one. It reads the tap region of the pass and the final norm of the
    /// weights, so `release` drops it before both.
    drafter: Option<Drafter<'static>>,
    pass: Option<Pass<'static>>,
    weights: *mut DeviceWeights<'static>,
    device: *mut CudaDevice,
}

impl Owner {
    fn new(device: CudaDevice) -> Self {
        Self {
            drafter: None,
            pass: None,
            weights: ptr::null_mut(),
            device: Box::into_raw(Box::new(device)),
        }
    }

    fn device(&self) -> &CudaDevice {
        // SAFETY: `device` is a live `Box` pointer from `new` until `release` sets it to null. A call after `release`
        // is a defect, and `release` runs only in `Drop` and in `close`, which consume the owner.
        unsafe { self.device.as_ref().expect("the device was released") }
    }

    fn load_weights(&mut self, dir: &Path, dense: nagaya_mk_cuda::repack::DenseFormat) -> Result<(), String> {
        // SAFETY: the device lives until `release`, and `release` drops the weights first (see the type).
        let device: &'static CudaDevice = unsafe { &*self.device };
        let weights = DeviceWeights::load_with_dense(device, dir, dense, |_| {})?;
        self.weights = Box::into_raw(Box::new(weights));
        Ok(())
    }

    fn open_pass_with_taps(&mut self, config: &PassConfig) -> Result<(), String> {
        assert!(
            self.drafter.is_none(),
            "a new pass would free the tap region that the drafter reads. This is a defect of the engine: report it"
        );
        // SAFETY: as in `open_pass`.
        let (device, weights): (&'static CudaDevice, &'static DeviceWeights<'static>) =
            unsafe { (&*self.device, self.weights.as_ref().expect("the weights are loaded")) };
        self.pass = Some(Pass::open_with_taps(device, weights, config)?);
        Ok(())
    }

    fn open_pass(&mut self, config: &PassConfig) -> Result<(), String> {
        assert!(
            self.drafter.is_none(),
            "a new pass would free the tap region that the drafter reads. This is a defect of the engine: report it"
        );
        // SAFETY: as in `load_weights`: the device and the weights live until `release` drops the pass first.
        let (device, weights): (&'static CudaDevice, &'static DeviceWeights<'static>) =
            unsafe { (&*self.device, self.weights.as_ref().expect("the weights are loaded")) };
        self.pass = Some(Pass::open(device, weights, config)?);
        Ok(())
    }

    /// Load the drafter of the folder `dir` with context rings for `slots` slots. The pass must be open with taps.
    fn open_drafter(&mut self, dir: &Path, slots: usize) -> Result<(), String> {
        // SAFETY: as in `open_pass`: the device, the weights and the pass live until `release` drops the drafter first.
        let (device, weights): (&'static CudaDevice, &'static DeviceWeights<'static>) =
            unsafe { (&*self.device, self.weights.as_ref().expect("the weights are loaded")) };
        let (region, max_rows) = self
            .pass()
            .tap_region()
            .ok_or("the drafter reads the taps of the pass, and the pass has no tap region")?;
        let taps = TapSource {
            region,
            max_rows,
            final_norm: weights.norm_bf16.ptr(),
        };
        let trunk = TrunkSource {
            embed: weights.embed.ptr(),
            embed_norm: weights.embed_norm.ptr(),
            head: weights.head.ptr(),
        };
        self.drafter = Some(Drafter::open(device, dir, slots, taps, trunk)?);
        Ok(())
    }

    fn drafter_mut(&mut self) -> Option<&mut Drafter<'static>> {
        self.drafter.as_mut()
    }

    /// The bytes of device memory that the weights hold.
    fn weights_bytes(&self) -> u64 {
        // SAFETY: the pointer is a live `Box` pointer after `load_weights`, until `release`.
        unsafe { self.weights.as_ref().expect("the weights are loaded") }.bytes() as u64
    }

    fn pass(&self) -> &Pass<'static> {
        self.pass.as_ref().expect("the pass is open")
    }

    fn pass_mut(&mut self) -> &mut Pass<'static> {
        self.pass.as_mut().expect("the pass is open")
    }

    /// Drop the pass, the weights and the device, in this order. The result is the count of device buffers that the
    /// pass and the weights left behind: 0 when each one freed its buffers.
    fn release(&mut self) -> usize {
        drop(self.drafter.take());
        drop(self.pass.take());
        if !self.weights.is_null() {
            // SAFETY: the pointer came from `Box::into_raw` in `load_weights`, and it is set to null here.
            drop(unsafe { Box::from_raw(self.weights) });
            self.weights = ptr::null_mut();
        }
        let Some(device) = (unsafe { self.device.as_ref() }) else {
            return 0;
        };
        let left = device.live_buffers();
        // SAFETY: the pointer came from `Box::into_raw` in `new`, and it is set to null here.
        drop(unsafe { Box::from_raw(self.device) });
        self.device = ptr::null_mut();
        left
    }
}

impl Drop for Owner {
    /// An open that fails after it made the owner frees what it took. `release` is safe to call a second time.
    fn drop(&mut self) {
        self.release();
    }
}

/// The Inkling 2 engine on one GB10 GPU.
pub struct Inkling2Sm121Engine {
    config: Config,
    limits: Limits,
    identity: Identity,
    held: Held,
    last_error: Option<String>,
    /// The first sticky error of the driver. After it, each call that uses the device panics.
    dead: Option<String>,
    /// The time of the digest of the checkpoint at the open, in milliseconds.
    digest_ms: u64,
    owner: Owner,
    /// A test asked for a failure of the next batch after the zero of its conv states (`fail_next_batch_for_test`).
    fault_next_batch: bool,
}

impl Drop for Inkling2Sm121Engine {
    /// Free the pass, the weights and the device. A buffer that is still live after it is a defect of the engine, and
    /// the drop panics (crash before you corrupt). A dead context cannot free its buffers, so it is not checked.
    fn drop(&mut self) {
        let left = self.owner.release();
        if left != 0 && self.dead.is_none() && !std::thread::panicking() {
            panic!(
                "the engine left {left} device buffers after it freed the pass and the weights. This is a defect of the \
                 engine: report it"
            );
        }
    }
}

/// The identity of an engine of `config` on a device with the driver `driver` and `sms` multiprocessors (spec 12.1).
pub(crate) fn identity_of(
    model: Model,
    checkpoint_digest: String,
    facts: TextFacts,
    config: &Config,
    (driver, sms): (i32, u32),
    drafter_digest: Option<&str>,
) -> Identity {
    let mut numbers: BTreeMap<String, String> = spec::identity_numbers(config);
    numbers.insert("driver".to_owned(), driver.to_string());
    numbers.insert("canary".to_owned(), "not run".to_owned());
    Identity {
        model: model.name().to_owned(),
        checkpoint_digest,
        family: facts.family.to_owned(),
        tokenizer_hash: facts.tokenizer_hash,
        template: facts.template,
        numbers,
        plan_table: format!("nvcc {NVCC_VERSION} sm_121a; cuda driver {driver}; {sms} multiprocessors"),
        // D11 rule 3: the block and the cache format define the reference bits.
        bit_settings: spec::bit_settings(config),
        canary_hash: String::new(),
        // What runs that moves no bit: the drafter (DFlash2 design 6.2).
        build: spec::identity_build(drafter_digest),
    }
}

/// The bytes of device memory that `limits` declares: the weights, the slots and the work.
pub(crate) fn device_bytes(limits: &Limits) -> u64 {
    limits
        .memory
        .mandatory
        .iter()
        .filter(|term| matches!(term.tier, Tier::Device(_)))
        .map(|term| term.bytes)
        .sum()
}

impl Inkling2Sm121Engine {
    /// Open the GPU at the PCI address `pci`, and upload the weights of the model folder of `config`.
    ///
    /// The open checks the config and the plan first, then the available memory of the GPU against the planned bytes, and
    /// only then it reads the whole checkpoint. After its allocations it checks that the GPU still holds a floor of
    /// available memory. The open refuses with a message that names the bytes, and it frees what it took.
    ///
    /// With `config.drafter` (the engine key `drafter`), the engine loads the DFlash2 drafter of that folder (DFlash2
    /// design, stages c1 and d2): the pass exports its taps, the device loads the drafter cubin, the engine commits the
    /// rows of each pass at 3 cycles into the drafter's context ring of the slot before the next trunk launch, and it
    /// declares `drafts` (`spec::draft_limits`). No output bit changes: the drafter writes only its own buffers.
    ///
    /// The plan counts the drafter in its term `drafter` (its weights, a context ring for each slot and its work;
    /// `spec::drafter_bytes`), so a machine that cannot hold it refuses before the load, with the bytes that are short
    /// (DFlash2 design 6.4). The plan refuses a drafter folder whose `config.json` or tensors differ from rev 4f9088ea
    /// before the GPU opens; the load refuses weights whose SHA-256 differs. After the load the open refuses a drafter
    /// that took more bytes than its term (`health::drafter_problem`).
    pub fn open(config: Config, pci: &str) -> Result<Self, String> {
        Self::open_with(config, pci)
    }

    /// [`Inkling2Sm121Engine::open`] with `config.drafter` set to `drafter`.
    pub fn open_with_drafter(config: Config, pci: &str, drafter: &Path) -> Result<Self, String> {
        Self::open_with(
            Config {
                drafter: Some(drafter.to_owned()),
                ..config
            },
            pci,
        )
    }

    fn open_with(config: Config, pci: &str) -> Result<Self, String> {
        let drafter = config.drafter.clone();
        let drafter = drafter.as_deref();
        config.check()?;
        let dir = config.model_dir.clone();
        // The plan reads the folder, the generation config and the header of the checkpoint. It gives the limits.
        let limits = spec::plan(&config)?;
        let model = Model::read(&dir)?;
        let mut device = CudaDevice::open_by_pci(pci, config.cache.cubin_for(config.dense))?;
        // The kernel of the blocks of a prefill. Its hash is in the identity (`block_cubin_blake3`).
        device.load_block_cubin(config.cache.block_cubin_for(config.dense))?;
        if drafter.is_some() {
            // `Config::check` refused a drafter with dense weights other than bf16.
            device.load_drafter_cubin(nagaya_mk_cuda::INKLING2_DRAFTER_CUBIN)?;
        }
        let planned = device_bytes(&limits);
        let (before, total) = device.available_bytes()?;
        let drafter_planned = spec::drafter_bytes(&config);
        if planned > before.bytes {
            return Err(crate::describe::open_memory_message(
                planned,
                before,
                total as u64,
                config.cache,
                drafter_planned.as_ref(),
            ));
        }
        let (driver, sms) = (device.driver_version(), device.sm_count());
        let config_path = dir.join("config.json");
        let config_text = std::fs::read_to_string(&config_path)
            .map_err(|e| format!("cannot read `{}`: {e}", config_path.display()))?;
        let facts = identity::text_facts_with(&dir, config.mode, config.template.as_deref())?;
        let digest_start = Instant::now();
        let digest = identity::checkpoint_digest_cached(&config_text, &dir.join(WEIGHTS_FILE))?;
        let digest_ms = digest_start.elapsed().as_millis() as u64;
        // The build of the identity names the drafter by the digest of its folder, through the same cache.
        let drafter_digest = drafter.map(identity::drafter_digest).transpose()?;

        let mut owner = Owner::new(device);
        owner.load_weights(&dir, config.dense)?;
        let planned_weights = limits
            .memory
            .mandatory
            .iter()
            .find(|term| term.name == "weights")
            .map_or(0, |term| term.bytes);
        if let Some(message) = weights_problem(owner.weights_bytes(), planned_weights) {
            return Err(message);
        }
        let extra_cycles = 1 + config.extra_runs / spec::CYCLE_LAYERS;
        let pass_config = PassConfig {
            seqs: config.seqs(),
            max_rows: config.max_block,
            max_cycles: extra_cycles,
            profile: false,
            format: config.cache,
        };
        if config.taps_on() {
            owner.open_pass_with_taps(&pass_config)?;
        } else {
            owner.open_pass(&pass_config)?;
        }
        if let Some(dir) = drafter {
            owner.open_drafter(dir, config.slots.len())?;
        }
        let drafter_allocated = owner.drafter.as_ref().map(Drafter::allocated);
        if let (Some(allocated), Some(planned)) = (drafter_allocated, drafter_planned)
            && let Some(message) = drafter_problem(allocated, planned)
        {
            return Err(message);
        }
        // The pre-check counted the planned bytes against the free bytes. After the allocations the GPU must still hold
        // a floor of free memory, because the free bytes of a unified memory are the memory of the machine.
        let counted = owner.weights_bytes()
            + owner.pass().slots.iter().map(|slot| slot.bytes() as u64).sum::<u64>()
            + drafter_allocated.map_or(0, |d| d.total());
        let (after, _) = owner.device().available_bytes()?;
        if let Some(message) = after_open_problem(counted, before.bytes, after.bytes, after.count) {
            return Err(message);
        }
        let identity = identity_of(model, digest, facts, &config, (driver, sms), drafter_digest.as_deref());
        let held = if drafter.is_some() {
            Held::with_drafts(&config.seqs(), config.extra_runs, config.cache)
        } else {
            Held::new(&config.seqs(), config.extra_runs, config.cache)
        };
        Ok(Self {
            config,
            limits,
            identity,
            held,
            last_error: None,
            dead: None,
            digest_ms,
            owner,
            fault_next_batch: false,
        })
    }

    /// The time that the open took to hash the checkpoint, in milliseconds.
    pub fn digest_millis(&self) -> u64 {
        self.digest_ms
    }

    /// The bytes of device memory that the weights hold.
    pub fn weights_bytes(&self) -> u64 {
        self.owner.weights_bytes()
    }

    /// The count of device buffers that the engine holds now. It is more than 0 while the engine is open.
    pub fn live_buffers(&self) -> usize {
        self.owner.device().live_buffers()
    }

    /// The free and the total bytes of device memory, as the driver reports them.
    pub fn memory_info(&self) -> Result<(usize, usize), String> {
        self.owner.device().memory_info()
    }

    /// Free the engine, and give the count of device buffers that it left behind: 0 when it freed each one. A test
    /// uses it to find a leak. The plain drop panics on a leak.
    pub fn close(mut self) -> usize {
        let left = self.owner.release();
        // The drop that follows finds the owner empty.
        left
    }

    /// Mark `slot` as poisoned, as a failed launch does. A test uses it to reach the state that a failed launch leaves,
    /// because a real failed launch needs a task that faults the GPU.
    #[doc(hidden)]
    pub fn poison_for_test(&mut self, slot: usize) {
        self.owner.pass_mut().slots[slot].poisoned = true;
    }

    /// Make the next batch fail after the zero of the conv states of its slots and before its launch, as a failure of
    /// the device at that point would. A test uses it to reach `fail_batch`: a real failure there needs a fault of the
    /// GPU. The batch then poisons every slot of the batch.
    #[doc(hidden)]
    pub fn fail_next_batch_for_test(&mut self) {
        self.fault_next_batch = true;
    }

    /// Panic when the context of the GPU is dead.
    fn guard(&self) {
        if let Some(why) = &self.dead {
            panic!(
                "the GPU context of the engine is dead after a sticky CUDA error: {why}. The engine cannot run again. \
                 Restart the process: a planned restart (spec 8.5) opens the engine again"
            );
        }
    }

    /// Take a failure of the device: a sticky error kills the engine.
    fn note_failure(&mut self, message: &str) {
        if is_sticky(message) && self.dead.is_none() {
            self.dead = Some(message.to_owned());
        }
    }

    fn poisoned(&self, slot: usize) -> bool {
        self.owner.pass().slots[slot].poisoned
    }

    fn poison(&mut self, slot: usize) {
        self.owner.pass_mut().slots[slot].poisoned = true;
    }

    fn poisoned_message(slot: usize) -> String {
        format!(
            "slot {slot} is poisoned by a failed call. Clear the slot with slot_clear before the next call that changes it"
        )
    }

    fn refuse_pass(&mut self, message: String) -> PassError {
        self.last_error = Some(message.clone());
        PassError {
            kind: PassErrorKind::Refused,
            message,
        }
    }

    fn refuse(&mut self, message: String) -> WriteResult {
        self.last_error = Some(message);
        WriteResult::Refused
    }

    fn refuse_read(&mut self, message: String) -> PartError {
        self.last_error = Some(message);
        PartError::Refused
    }

    /// A device call failed after it may have changed `slot`: poison the slot, and keep the cause.
    fn fail_slot(&mut self, slot: usize, message: String) {
        self.note_failure(&message);
        self.poison(slot);
        self.last_error = Some(message);
    }

    /// Commit the rows that wait in the tap region (`drafter::context`), before a trunk launch writes over it (DFlash2
    /// design 5.2: the commit-only launch). A failed commit touches no trunk byte: the slot's drafter context restarts
    /// at its count, and the pass goes on. After a sticky error the engine is dead, and the call returns it.
    fn flush_drafts(&mut self) -> Result<(), PassError> {
        let Some(pending) = self.held.drafts.as_mut().and_then(|d| d.take_flush()) else {
            return Ok(());
        };
        let drafter = self
            .owner
            .drafter_mut()
            .expect("an engine whose held state has a drafter context holds a drafter");
        let Err(message) = drafter.commit(pending.slot, pending.pos0, pending.rows) else {
            return Ok(());
        };
        self.note_failure(&message);
        let n = self.held.n[pending.slot];
        if let Some(drafts) = self.held.drafts.as_mut() {
            drafts.commit_failed(pending, n);
        }
        if self.dead.is_some() {
            self.last_error = Some(message.clone());
            return Err(PassError {
                kind: PassErrorKind::Ran(PassStatus::Poison),
                message,
            });
        }
        eprintln!(
            "nagaya-mk-inkling2-sm121: {message}. The drafter's context of slot {} restarts at {n}; no trunk byte changed",
            pending.slot
        );
        Ok(())
    }

    /// The device bytes that the drafter allocated, by part, or `None` with no drafter. For the gate that the plan's
    /// `drafter` term equals them.
    pub fn drafter_allocated(&self) -> Option<crate::drafter::memory::DrafterBytes> {
        self.owner.drafter.as_ref().map(Drafter::allocated)
    }

    /// The count of the drafter's commits, or `None` with no drafter. For tests.
    #[doc(hidden)]
    pub fn drafter_commits(&self) -> Option<u64> {
        self.owner.drafter.as_ref().map(|d| d.commits)
    }

    /// The bytes of the drafter's context ring of `slot`. For tests.
    #[doc(hidden)]
    pub fn drafter_ring(&self, slot: usize) -> Result<Vec<u8>, String> {
        self.owner
            .drafter
            .as_ref()
            .ok_or("the engine has no drafter")?
            .ring_bytes(slot)
    }

    /// The drafter's context state (`draft_from` and the pending rows). For tests.
    #[doc(hidden)]
    pub fn drafter_context(&self) -> Option<&crate::drafter::context::DraftContext> {
        self.held.drafts.as_ref()
    }

    /// The pass of a block that the checks passed. Its error says whether the call changed the slot.
    fn run_block(&mut self, block: &Block) -> Result<Vec<f32>, PassError> {
        let slot = block.slot;
        if block.zero_conv() {
            // A pass at position 0 starts from conv states of zeros (engine-abi "Inkling 2", "Position 0 and no way
            // back"). A restore can have written a conv state with no count.
            if let Err(message) = self.owner.pass_mut().slots[slot].clear() {
                self.fail_slot(slot, message.clone());
                return Err(PassError {
                    kind: PassErrorKind::Ran(PassStatus::Poison),
                    message,
                });
            }
        }
        let position = self.owner.pass().slots[slot].position;
        assert_eq!(
            position, block.pos0,
            "slot {slot} holds {position} positions in the pass, and the held state says {}. This is a defect of the \
             engine: report it",
            block.pos0
        );
        // The pass keeps the launches of the last call. Clear them, so that a launch in the list is a launch of this call.
        self.owner.pass_mut().launches.clear();
        // A segment with decode rows (a verify pass of drafts, at most 8 rows) runs in decode order: each row has the
        // bits of its decode step. Any other block runs in its plain form.
        let pass = self.owner.pass_mut();
        let result = if block.decode_rows {
            pass.run_verify(slot, block.cycles, &block.tokens, &block.logit_rows)
        } else {
            pass.run_slot(slot, block.cycles, &block.tokens, &block.logit_rows)
        };
        match result {
            Ok(logits) => Ok(logits),
            Err(message) => {
                // The slot changed when a launch ran, even when a later step failed. The pass poisons a slot itself
                // after a failed launch. A failure after a good launch, or after the zero of the conv state, is
                // another change that the pass does not flag.
                let launched = !self.owner.pass().launches.is_empty();
                let changed = launched || block.zero_conv();
                if changed || self.poisoned(slot) {
                    self.fail_slot(slot, message.clone());
                    Err(PassError {
                        kind: PassErrorKind::Ran(PassStatus::Poison),
                        message,
                    })
                } else {
                    Err(self.refuse_pass(message))
                }
            }
        }
    }
}

impl Inkling2Sm121Engine {
    /// The pass of a batch of decode rows (milestone 37 step 12): 2 to 8 segments, one token each on its own slot. The
    /// checks of `Held::check_batch` run first, so a refused batch changes nothing. Each slot at position 0 starts from
    /// conv states of zeros, then one launch runs every row (`Pass::run_batch`). The outputs are the logits of each
    /// segment, in the order of the segments. A failure after a slot changed (a zero or a launch) poisons every slot of
    /// the batch (`held::failure_poisons`).
    ///
    /// Proposed: a pass of one segment keeps the plain path, so a lone decode keeps the plain form of the ops.
    fn pass_batch(&mut self, segments: &[Segment]) -> Result<PassOut, PassError> {
        let blocks = match self.held.check_batch(segments, self.config.max_block) {
            Ok(blocks) => blocks,
            Err(message) => return Err(self.refuse_pass(message)),
        };
        if let Some(block) = blocks.iter().find(|b| self.poisoned(b.slot)) {
            return Err(self.refuse_pass(Self::poisoned_message(block.slot)));
        }
        for block in &blocks {
            let position = self.owner.pass().slots[block.slot].position;
            assert_eq!(
                position, block.pos0,
                "slot {} holds {position} positions in the pass, and the held state says {}. This is a defect of the \
                 engine: report it",
                block.slot, block.pos0
            );
        }
        self.flush_drafts()?;
        let start = Instant::now();
        let zeroed = zero_conv_slots(&blocks);
        for slot in &zeroed {
            // A row at position 0 starts from conv states of zeros, as a pass at position 0 does.
            if let Err(message) = self.owner.pass_mut().slots[*slot].clear() {
                return Err(self.fail_batch(&blocks, message));
            }
        }
        if std::mem::take(&mut self.fault_next_batch) {
            return Err(self.fail_batch(
                &blocks,
                "a fault that a test asked for, after the zero of the conv states and before the launch".to_owned(),
            ));
        }
        self.owner.pass_mut().launches.clear();
        let cycles = blocks[0].cycles;
        let result = self.owner.pass_mut().run_batch(cycles, &batch_rows(&blocks));
        let logits = match result {
            Ok(logits) => logits,
            Err(message) => {
                let launched = !self.owner.pass().launches.is_empty();
                let poisoned = blocks.iter().any(|b| self.poisoned(b.slot));
                if launched || !zeroed.is_empty() || poisoned {
                    return Err(self.fail_batch(&blocks, message));
                }
                return Err(self.refuse_pass(message));
            }
        };
        let outputs = logits
            .as_chunks::<LOGITS>()
            .0
            .iter()
            .map(|row| Output {
                name: "logits".to_owned(),
                dtype: Dtype::F32,
                bytes: row.iter().flat_map(|value| value.to_le_bytes()).collect(),
            })
            .collect();
        self.held.ran_batch(&blocks);
        Ok(PassOut {
            status: PassStatus::Ok,
            ms: start.elapsed().as_millis() as u64,
            outputs,
        })
    }

    /// A failure of a batch after it may have changed its slots: poison each slot of the batch, and keep the cause.
    fn fail_batch(&mut self, blocks: &[Block], message: String) -> PassError {
        self.note_failure(&message);
        for slot in failure_poisons(blocks) {
            self.poison(slot);
        }
        self.last_error = Some(message.clone());
        PassError {
            kind: PassErrorKind::Ran(PassStatus::Poison),
            message,
        }
    }
}

impl Engine for Inkling2Sm121Engine {
    fn identity(&self) -> Identity {
        self.identity.clone()
    }

    fn limits(&self) -> Limits {
        self.limits.clone()
    }

    /// A block that the model of time puts above `max_quantum_ms` declares a bound (`bound::pass_bound_ms`). A pass that
    /// the checks refuse runs nothing, so it declares none, and `pass` gives the refusal.
    fn pass_bound_ms(&self, segments: &[Segment], taps: &[Tap]) -> Result<Option<std::num::NonZeroU32>, String> {
        if !taps.is_empty() {
            return Ok(None);
        }
        Ok(crate::bound::pass_bound_of(&self.held, segments, self.config.max_block))
    }

    fn pass(&mut self, segments: &[Segment], taps: &[Tap]) -> Result<PassOut, PassError> {
        self.guard();
        self.last_error = None;
        if !taps.is_empty() {
            return Err(self.refuse_pass(format!(
                "the pass names {} taps; the engine declares no taps yet, for a block or a batch",
                taps.len()
            )));
        }
        if segments.len() > 1 {
            return self.pass_batch(segments);
        }
        let block = match self.held.check_pass(segments, self.config.max_block) {
            Ok(block) => block,
            Err(message) => return Err(self.refuse_pass(message)),
        };
        if self.poisoned(block.slot) {
            return Err(self.refuse_pass(Self::poisoned_message(block.slot)));
        }
        if let Err(message) = check_logit_rows(&block.logit_rows) {
            return Err(self.refuse_pass(message));
        }
        self.flush_drafts()?;
        let start = Instant::now();
        let logits = self.run_block(&block)?;
        let outputs = logits
            .as_chunks::<LOGITS>()
            .0
            .iter()
            .map(|row| Output {
                name: "logits".to_owned(),
                dtype: Dtype::F32,
                bytes: row.iter().flat_map(|value| value.to_le_bytes()).collect(),
            })
            .collect();
        self.held.ran(&block);
        Ok(PassOut {
            status: PassStatus::Ok,
            ms: start.elapsed().as_millis() as u64,
            outputs,
        })
    }

    /// Why the last call that returns a status failed, or `None` when it did not fail. Each such call clears it first.
    fn last_error(&self) -> Option<String> {
        self.last_error.clone()
    }

    fn parts(&mut self) -> Option<&mut dyn Parts> {
        Some(self)
    }

    fn slots(&mut self) -> Option<&mut dyn Slots> {
        Some(self)
    }

    fn coverage(&mut self) -> Option<&mut dyn Coverage> {
        Some(self)
    }

    /// The drafts of the DFlash2 drafter, when the engine was opened with one (`config.drafter`).
    fn drafts(&mut self) -> Option<&mut dyn Drafts> {
        if self.held.drafts.is_some() { Some(self) } else { None }
    }
}

impl Parts for Inkling2Sm121Engine {
    /// Read a fixed part whole, or the rows of a row part from its base: as many as `out` holds. A run that the count
    /// of the slot does not reach reads as zeros, and the part `cycles` reads the count (engine-abi "Inkling 2").
    fn part_read(&mut self, state: State, part: PartId, out: &mut [u8]) -> Result<(), PartError> {
        self.guard();
        self.last_error = None;
        let (slot, which, from, source) = match self.held.check_part_read(state, part, out.len()) {
            Ok(found) => found,
            Err(message) => return Err(self.refuse_read(message)),
        };
        let read = match (which, source) {
            (_, Source::Zeros) => {
                out.fill(0);
                Ok(())
            }
            (_, Source::Count(count)) => {
                out.copy_from_slice(&count.to_le_bytes());
                Ok(())
            }
            (Part::Conv(s), Source::Device) => self.owner.pass().slots[slot].read_conv(s).map(|bytes| {
                debug_assert_eq!(bytes.len() as u64, CONV_BYTES);
                out.copy_from_slice(&bytes);
            }),
            (_, Source::Device) => {
                let rows = out.len() as u64 / self.held.row_bytes();
                self.read_rows(slot, which, from, rows, out)
            }
        };
        read.map_err(|message| {
            self.fail_slot(slot, message);
            PartError::Failed
        })
    }

    /// Write a fixed part whole: a conv part, or the count of cycles. The slot holds no token until `set_n`.
    fn part_write(&mut self, state: State, part: PartId, bytes: &[u8]) -> WriteResult {
        self.guard();
        self.last_error = None;
        let (slot, which) = match self.held.check_part_write(state, part, bytes) {
            Ok(found) => found,
            Err(message) => return self.refuse(message),
        };
        if self.poisoned(slot) {
            return self.refuse(Self::poisoned_message(slot));
        }
        if which == Part::Cycles {
            let count = u32::from_le_bytes(bytes.try_into().expect("check_part_write took 4 bytes"));
            self.held.wrote_count(slot, count);
            return WriteResult::Ok;
        }
        if let Err(message) = self.owner.pass_mut().slots[slot].write_conv(which.state(), bytes) {
            self.fail_slot(slot, message);
            return WriteResult::Failed;
        }
        self.held.wrote(slot, part, None, zeros(bytes));
        WriteResult::Ok
    }

    fn cells_read(&mut self, state: State, part: PartId, from: u64, n: u64, out: &mut [u8]) -> Result<(), PartError> {
        self.guard();
        self.last_error = None;
        let (slot, which, source) = match self.held.check_read(state, part, from, n, out.len()) {
            Ok(found) => found,
            Err(message) => return Err(self.refuse_read(message)),
        };
        let read = match source {
            Source::Device => self.read_rows(slot, which, from, n, out),
            Source::Zeros | Source::Count(_) => {
                out.fill(0);
                Ok(())
            }
        };
        read.map_err(|message| {
            self.fail_slot(slot, message);
            PartError::Failed
        })
    }

    /// Write the rows of positions `from` to `from + n`. A ring keeps the last of them. The slot holds no token until
    /// `set_n`, so a pass cannot read rows of two states.
    fn cells_write(&mut self, state: State, part: PartId, from: u64, n: u64, bytes: &[u8]) -> WriteResult {
        self.guard();
        self.last_error = None;
        let (slot, which, kept) = match self.held.check_cells_write(state, part, from, n, bytes.len()) {
            Ok(found) => found,
            Err(message) => return self.refuse(message),
        };
        if let Err(message) = check_values(self.held.format, bytes) {
            return self.refuse(message);
        }
        if self.poisoned(slot) {
            return self.refuse(Self::poisoned_message(slot));
        }
        let row = self.held.row_bytes() as usize;
        let kept_bytes = &bytes[(kept.start - from) as usize * row..(kept.end - from) as usize * row];
        let value = matches!(which, Part::V(_));
        let written = self.owner.pass().slots[slot].write_cells(
            which.state(),
            value,
            kept.start as usize,
            (kept.end - kept.start) as usize,
            kept_bytes,
        );
        if let Err(message) = written {
            self.fail_slot(slot, message);
            return WriteResult::Failed;
        }
        self.held.wrote(slot, part, Some(from..from + n), zeros(bytes));
        WriteResult::Ok
    }

    fn set_n(&mut self, state: State, n: u64) -> WriteResult {
        self.guard();
        self.last_error = None;
        let slot = match self.held.check_set_n(state, n) {
            Ok(slot) => slot,
            Err(message) => return self.refuse(message),
        };
        if n == 0 {
            // A count of 0 empties the slot: the conv states go to zeros, and the poison goes.
            if let Err(message) = self.owner.pass_mut().slots[slot].clear() {
                self.fail_slot(slot, message);
                return WriteResult::Failed;
            }
        } else {
            if self.poisoned(slot) {
                return self.refuse(Self::poisoned_message(slot));
            }
            if let Err(message) = self.owner.pass_mut().slots[slot].set_position(n as usize) {
                self.fail_slot(slot, message);
                return WriteResult::Failed;
            }
        }
        self.held.set_n(slot, n);
        WriteResult::Ok
    }
}

impl Inkling2Sm121Engine {
    /// Lower the token count of the slot of `state` to `n` after a block of drafts whose rows above `n` the sampler
    /// refused. Every state a row writes is keyed by its position, so nothing is saved or run again: the next pass
    /// writes over the refused rows before it reads them, and no read or snapshot reaches a row above the count. The
    /// count goes back by at most one block (8 rows) from the end of the farthest pass since the last clear or restore,
    /// and never below a restored count (`crate::rewind`). A refused call changes nothing. `Drafts::rewind` calls it.
    pub fn rewind(&mut self, state: State, n: u64) -> WriteResult {
        self.guard();
        self.last_error = None;
        let slot = match self.held.check_rewind(state, n) {
            Ok(slot) => slot,
            Err(message) => return self.refuse(message),
        };
        if self.poisoned(slot) {
            return self.refuse(Self::poisoned_message(slot));
        }
        if let Err(message) = self.owner.pass_mut().rewind(slot, n as usize) {
            // The held rules and the slot keep the same reach, so this is a defect; the slot did not change.
            return self.refuse(format!(
                "the held state allows the rewind of slot {slot} to {n}, and the device slot refuses it: {message}. \
                 This is a defect of the engine: report it"
            ));
        }
        self.held.rewind(slot, n);
        WriteResult::Ok
    }

    /// One drafter launch for the slot of `state` (DFlash2 design 1.1, 4.3): the commit of the rows that wait, then the
    /// draft of the block after `anchor` (the last sampled token, not fed) at the slot's count. The result holds 7
    /// drafts and their confidences (`DraftOut`, the shape of `nagaya_abi::Drafts::draft`).
    ///
    /// `Refused` (nothing changed, the rows that wait still wait): no such state, no drafter, a poisoned slot, an open
    /// restore, an anchor out of the vocabulary. `Failed`: the launch failed or met a value that was not finite; the
    /// slot's drafter context restarts at its count (and that of the rows that waited, when they were part of the
    /// launch). A draft writes only the drafter's buffers, so no trunk byte changes and no slot is poisoned.
    ///
    /// `Drafts::draft` calls it (`engine/drafts.rs`); another name, so the trait method and this one never shadow each
    /// other.
    pub fn draft_block(&mut self, state: State, anchor: u32) -> Result<DraftOut, DraftError> {
        self.guard();
        self.last_error = None;
        let out = self.draft_block_inner(state, anchor);
        if let Err(DraftError::Refused(message) | DraftError::Failed(message)) = &out {
            self.last_error = Some(message.clone());
        }
        out
    }

    fn draft_block_inner(&mut self, state: State, anchor: u32) -> Result<DraftOut, DraftError> {
        let slot = self
            .held
            .slot(state)
            .ok_or_else(|| DraftError::Refused(format!("the engine has no {state:?}")))?;
        if self.held.drafts.is_none() {
            return Err(DraftError::Refused(
                "the engine has no drafter. Open it with a drafter folder to draft".to_owned(),
            ));
        }
        if self.poisoned(slot) {
            return Err(DraftError::Refused(Self::poisoned_message(slot)));
        }
        if self.held.restoring(slot) {
            return Err(DraftError::Refused(format!(
                "slot {slot} has an open restore: parts got bytes and no set_n. Finish the restore with set_n first"
            )));
        }
        let n = self.held.n[slot];
        let context = self.held.drafts.as_mut().expect("checked above");
        let lo = context.lo(slot, n);
        // The checks of the params come before the pending rows are taken, so a refused call changes nothing.
        crate::drafter::draft::draft_params(&mut Default::default(), self.held.n.len(), slot, anchor, n, lo)
            .map_err(DraftError::Refused)?;
        let pending = context.take_flush();
        let pending_n = pending.map(|p| self.held.n[p.slot]);
        let drafter = self
            .owner
            .drafter_mut()
            .expect("an engine whose held state has a drafter context holds a drafter");
        match drafter.draft(slot, pending.map(|p| (p.slot, p.pos0, p.rows)), anchor, n, lo) {
            Ok(result) => Ok(DraftOut {
                tokens: result.tokens.to_vec(),
                confidence: result.confidence.to_vec(),
            }),
            Err(message) => {
                self.note_failure(&message);
                let context = self.held.drafts.as_mut().expect("checked above");
                if let (Some(p), Some(count)) = (pending, pending_n) {
                    context.commit_failed(p, count);
                }
                context.draft_failed(slot, n);
                Err(DraftError::Failed(message))
            }
        }
    }

    /// Read the rows `from` to `from + n` of a row part of `slot` into `out`.
    fn read_rows(&self, slot: usize, part: Part, from: u64, n: u64, out: &mut [u8]) -> Result<(), String> {
        let value = matches!(part, Part::V(_));
        let bytes = self.owner.pass().slots[slot].read_cells(part.state(), value, from as usize, n as usize)?;
        out.copy_from_slice(&bytes);
        Ok(())
    }
}

/// True when every byte is zero: the bytes of an inactive run.
fn zeros(bytes: &[u8]) -> bool {
    bytes.iter().all(|byte| *byte == 0)
}

impl Slots for Inkling2Sm121Engine {
    fn slot_high(&self, slot: SlotId) -> u64 {
        self.held.n.get(slot as usize).copied().unwrap_or(0)
    }

    /// Empty a slot: its count of positions and cycles go to 0, its conv states go to zeros, and its poison goes. The
    /// planes of the cache stay as they are: a pass reads only the rows that it or a restore wrote.
    fn slot_clear(&mut self, slot: SlotId) -> WriteResult {
        self.guard();
        self.last_error = None;
        let slot = slot as usize;
        if slot >= self.held.n.len() {
            return self.refuse(format!("the engine has no slot {slot}"));
        }
        if let Err(message) = self.owner.pass_mut().slots[slot].clear() {
            self.fail_slot(slot, message);
            return WriteResult::Failed;
        }
        self.held.clear(slot);
        WriteResult::Ok
    }
}

impl Coverage for Inkling2Sm121Engine {
    fn coverage(&self, state: State, part: PartId, bytes: &[u8]) -> CoverageSpan {
        self.held.coverage(state, part, bytes)
    }

    fn fits(&self, coverage: &CoverageSpan, slot: SlotId) -> Result<(), String> {
        self.held.fits(slot as usize, coverage)
    }
}
