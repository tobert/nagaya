//! The `nagaya_abi::Engine` implementation on top of the `gfx1151` Qwen4 megakernel worker.

use std::sync::{Arc, Mutex};

use nagaya_abi::{
    Control, ControlItem, Coverage, CoverageSpan, Dtype, Engine, Identity, Limits, Output, PartError, PartId, Parts,
    PassError, PassErrorKind, PassOut, PassStatus, Seal, SealError, Segment, SegmentInputs, SlotId, Slots, State, Tap,
    WriteResult,
};

use crate::canary::CanaryCheck;
use crate::control::{self, TapSet};
use crate::media::{self, LatentOverride};
use crate::spec::{self, SlotClass};
use crate::worker::{Call, ClassReading, PassProblem, PassRequest, Qwen4Error, Qwen4Paths, Worker, start};

/// Singleton worker for this process: its HIP runtime stays resident until exit (spec 3.3).
/// Weights load and unload with active handles/holds (engine-abi "close").
/// Stored in a `Mutex<Option<_>>` so transient start failures (e.g. low MemAvailable before an unload) are retryable.
static WORKER: Mutex<Option<Arc<Worker>>> = Mutex::new(None);

fn worker(paths: Qwen4Paths, classes: &[SlotClass]) -> Result<Arc<Worker>, Qwen4Error> {
    let mut guard = WORKER
        .lock()
        .map_err(|_| Qwen4Error::new("Qwen4 worker mutex poisoned; restart the process"))?;
    let worker = if let Some(existing) = guard.as_ref() {
        Arc::clone(existing)
    } else {
        let started = start(paths.clone(), classes.to_vec())?;
        *guard = Some(Arc::clone(&started));
        started
    };
    drop(guard);
    if worker.paths() != &paths {
        return Err(Qwen4Error::new(
            "QWEN4_MODEL_DIR changed after the Qwen4 engine opened".to_owned(),
        ));
    }
    if worker.classes() != classes {
        return Err(Qwen4Error::new(
            "Qwen4 slot classes changed after the engine opened; use one slot pool per process".to_owned(),
        ));
    }
    Ok(worker)
}

/// Describe `Identity` and `Limits` for `QWEN4_MODEL_DIR` and `DEFAULT_SLOT_CLASSES` with no GPU.
pub fn describe() -> Result<(Identity, Limits), Qwen4Error> {
    describe_with(
        &Qwen4Paths::from_env()?,
        &spec::DEFAULT_SLOT_CLASSES,
        CanaryCheck::Record,
    )
}

/// Describe `Identity` and `Limits` for explicit `paths`, `classes`, and `CanaryCheck` with no GPU.
pub fn describe_with(
    paths: &Qwen4Paths,
    classes: &[SlotClass],
    check: CanaryCheck,
) -> Result<(Identity, Limits), Qwen4Error> {
    crate::worker::describe(paths, classes, check)
}

/// Open the Qwen4 engine from `QWEN4_MODEL_DIR` with `DEFAULT_SLOT_CLASSES` and checked canary.
pub fn open() -> Result<Qwen4Engine, Qwen4Error> {
    open_with(CanaryCheck::Record)
}

/// Open the Qwen4 engine from `QWEN4_MODEL_DIR` with `DEFAULT_SLOT_CLASSES` and explicit `CanaryCheck`.
pub fn open_with(check: CanaryCheck) -> Result<Qwen4Engine, Qwen4Error> {
    open_with_classes(&Qwen4Paths::from_env()?, &spec::DEFAULT_SLOT_CLASSES, check)
}

/// Open the Qwen4 engine with explicit `paths`, `classes`, and `CanaryCheck`.
pub fn open_with_classes(
    paths: &Qwen4Paths,
    classes: &[SlotClass],
    check: CanaryCheck,
) -> Result<Qwen4Engine, Qwen4Error> {
    let worker = worker(paths.clone(), classes)?;
    let load_canary = worker.acquire_checked(check)?;
    let pool = match worker.open_states(classes) {
        Ok(pool) => pool,
        Err(error) => {
            worker.release();
            return Err(error);
        }
    };
    Ok(Qwen4Engine {
        worker,
        classes: classes.to_vec(),
        states: pool.ids.into_iter().map(Some).collect(),
        readings: pool.readings,
        last_error: None,
        load_canary,
    })
}

/// The `mk-qwen4-gfx1151` engine handle.
pub struct Qwen4Engine {
    worker: Arc<Worker>,
    classes: Vec<SlotClass>,
    states: Vec<Option<u64>>,
    readings: Vec<ClassReading>,
    last_error: Option<String>,
    load_canary: crate::canary::Report,
}

impl Qwen4Engine {
    fn context(&self, state: State) -> Option<u64> {
        let State::Slot(slot) = state;
        self.states.get(slot as usize).copied().flatten()
    }

    pub fn n(&self, state: State) -> Result<u64, Qwen4Error> {
        let id = self
            .context(state)
            .ok_or_else(|| Qwen4Error::new(format!("{state:?} is not in this engine")))?;
        self.worker.n(id).map(u64::from)
    }

    pub fn capacity(&self, state: State) -> Result<u64, Qwen4Error> {
        let id = self
            .context(state)
            .ok_or_else(|| Qwen4Error::new(format!("{state:?} is not in this engine")))?;
        self.worker.max(id).map(u64::from)
    }

    pub fn poisoned(&self, state: State) -> Result<bool, Qwen4Error> {
        let id = self
            .context(state)
            .ok_or_else(|| Qwen4Error::new(format!("{state:?} is not in this engine")))?;
        self.worker.poisoned(id)
    }

    pub fn owns_kv(&self, state: State) -> Result<bool, Qwen4Error> {
        let id = self
            .context(state)
            .ok_or_else(|| Qwen4Error::new(format!("{state:?} is not in this engine")))?;
        self.worker.owns_kv(id)
    }

    pub fn part_bytes(&self, part: u32, n: u32) -> Result<u64, Qwen4Error> {
        spec::stored_part(part)?;
        self.worker
            .part_bytes(part, n)
            .ok_or_else(|| Qwen4Error::new("the Qwen4 engine worker stopped; restart the process"))
    }

    pub fn pass_scratch(&self) -> u64 {
        self.worker.spec().pass_scratch
    }

    pub fn load_canary(&self) -> &crate::canary::Report {
        &self.load_canary
    }

    pub fn canary(&self) -> Result<crate::canary::Report, Qwen4Error> {
        self.worker.canary()
    }

    pub fn pool_readings(&self) -> &[ClassReading] {
        &self.readings
    }

    fn failed(&mut self, message: String) -> PassError {
        self.last_error = Some(message.clone());
        refused(message)
    }

    fn write_result(&mut self, call: Call) -> WriteResult {
        match call {
            Call::Ok => WriteResult::Ok,
            Call::Refused(message) => {
                self.last_error = Some(message);
                WriteResult::Refused
            }
            Call::Failed(message) => {
                self.last_error = Some(message);
                WriteResult::Failed
            }
        }
    }
}

fn write_from(from: u64) -> Result<(), String> {
    if from == 0 {
        Ok(())
    } else {
        Err(format!(
            "the Qwen4 engine writes rows from 0 and cannot place rows at position {from}; write from 0"
        ))
    }
}

impl Drop for Qwen4Engine {
    fn drop(&mut self) {
        let ids = std::mem::take(&mut self.states).into_iter().flatten().collect();
        self.worker.free_states(ids);
        self.worker.release();
    }
}

/// Keeps the engine's weights loaded without holding a context pool (for tests/benches).
pub struct Hold {
    worker: Arc<Worker>,
}

pub fn hold() -> Result<Hold, Qwen4Error> {
    hold_with(
        &Qwen4Paths::from_env()?,
        &spec::DEFAULT_SLOT_CLASSES,
        CanaryCheck::Record,
    )
}

pub fn hold_with(paths: &Qwen4Paths, classes: &[SlotClass], check: CanaryCheck) -> Result<Hold, Qwen4Error> {
    let worker = worker(paths.clone(), classes)?;
    worker.acquire_checked(check)?;
    Ok(Hold { worker })
}

impl Drop for Hold {
    fn drop(&mut self) {
        self.worker.release();
    }
}

fn logit_outputs(bytes: &[u8], wants: &[bool], row: usize) -> Result<Vec<Output>, PassError> {
    let mut outputs = Vec::new();
    for (index, want) in wants.iter().enumerate() {
        if !*want {
            continue;
        }
        let start = index * row;
        let end = start + row;
        let Some(slice) = bytes.get(start..end) else {
            return Err(PassError {
                kind: PassErrorKind::Ran(PassStatus::Poison),
                message: format!(
                    "the Qwen4 engine returned {} logits bytes, but segment {index} needs bytes {start}..{end}",
                    bytes.len()
                ),
            });
        };
        outputs.push(Output {
            name: "logits".to_owned(),
            dtype: Dtype::F32,
            bytes: slice.to_vec(),
        });
    }
    Ok(outputs)
}

fn tap_outputs(bytes: Vec<(&'static str, Vec<u8>)>, wants: &[bool], taps: TapSet) -> Result<Vec<Output>, PassError> {
    let fault = |message: String| PassError {
        kind: PassErrorKind::Ran(PassStatus::Poison),
        message,
    };
    let layout = control::tap_layout(wants, taps).map_err(fault)?;
    if bytes.len() != layout.len() {
        return Err(fault(format!(
            "the Qwen4 engine returned {} tap outputs, but the pass asks for {}",
            bytes.len(),
            layout.len()
        )));
    }
    let mut outputs = Vec::with_capacity(layout.len());
    for (want, (name, bytes)) in layout.iter().zip(bytes) {
        if name != want.name || bytes.len() != want.bytes {
            return Err(fault(format!(
                "the Qwen4 engine returned tap `{name}` of {} bytes, but segment {} needs `{}` of {} bytes",
                bytes.len(),
                want.segment,
                want.name,
                want.bytes
            )));
        }
        outputs.push(Output {
            name: name.to_owned(),
            dtype: Dtype::F32,
            bytes,
        });
    }
    Ok(outputs)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SegmentContext {
    id: u64,
    n: u64,
}

#[derive(Debug, Default, PartialEq)]
struct PassPlan {
    contexts: Vec<u64>,
    lens: Vec<u32>,
    tokens: Vec<i32>,
    wants: Vec<bool>,
    control: Vec<Vec<ControlItem>>,
    taps: TapSet,
    latent_rows: Vec<LatentOverride>,
}

impl PassPlan {
    fn want_logits(&self) -> bool {
        self.wants.iter().any(|want| *want)
    }
}

fn refused(message: String) -> PassError {
    PassError {
        kind: PassErrorKind::Refused,
        message,
    }
}

fn plan_pass(segments: &[Segment], taps: &[Tap], contexts: &[SegmentContext]) -> Result<PassPlan, PassError> {
    assert_eq!(segments.len(), contexts.len(), "every segment needs its context");
    let tap_set = control::tap_set(taps).map_err(refused)?;
    let mut plan = PassPlan {
        taps: tap_set,
        ..PassPlan::default()
    };
    for (index, segment) in segments.iter().enumerate() {
        let context = contexts[index];
        if let Some(problem) = control::list_problem(index, &segment.control) {
            return Err(refused(problem));
        }
        let (segment_tokens, segment_rows) = match &segment.inputs {
            SegmentInputs::Tokens(tokens) => (tokens, None),
            SegmentInputs::TokensAndRows { tokens, rows } => (tokens, Some(rows.as_slice())),
            SegmentInputs::Rows(_) => {
                return Err(refused(format!(
                    "segment {index}: the Qwen4 engine takes token ids (with optional latent rows), not rows alone"
                )));
            }
        };
        if segment_tokens.is_empty() {
            return Err(refused(format!(
                "segment {index} has no tokens; give each segment at least one token"
            )));
        }
        if segment.positions.len() != segment_tokens.len() {
            return Err(refused(format!(
                "segment {index} has {} tokens and {} positions",
                segment_tokens.len(),
                segment.positions.len()
            )));
        }
        for (offset, position) in segment.positions.iter().enumerate() {
            let want = context.n + offset as u64;
            if *position != want {
                return Err(refused(format!(
                    "segment {index} has position {position}, but the Qwen4 engine appends at {want}: \
                     the context holds {} tokens; start the segment at {want}",
                    context.n
                )));
            }
        }
        if segment.layer_loop.is_some() || segment.cycles.is_some() {
            return Err(refused(format!(
                "segment {index}: the Qwen4 engine declares no layer_loops or cycles; send neither"
            )));
        }
        let pass_row_base = plan.tokens.len() as u32;
        match segment_rows {
            None => {
                if !segment.meta.is_empty() {
                    return Err(refused(format!(
                        "segment {index} has {} metadata bytes with Tokens input; send TokensAndRows with latent rows or empty metadata",
                        segment.meta.len()
                    )));
                }
            }
            Some(rows) => {
                let overrides =
                    media::parse_latent_segment(index, context.n, segment_tokens, &segment.meta, rows, pass_row_base)
                        .map_err(refused)?;
                plan.latent_rows.extend(overrides);
            }
        }
        for token in segment_tokens {
            if *token >= spec::VOCAB {
                return Err(refused(format!(
                    "segment {index}: token {token} is past the vocabulary of {}; send an id below that count",
                    spec::VOCAB
                )));
            }
        }
        let mut want_logits = false;
        if !segment.outputs.logit_rows.is_empty() {
            let last = *segment.positions.last().expect("token count is non-zero");
            if segment.outputs.logit_rows != [last] {
                return Err(refused(format!(
                    "segment {index} asks for logit rows {:?}, but the Qwen4 engine gives only the row at its last token {last}",
                    segment.outputs.logit_rows
                )));
            }
            want_logits = true;
        }
        plan.contexts.push(context.id);
        plan.lens.push(segment_tokens.len() as u32);
        plan.tokens.extend(segment_tokens.iter().map(|token| *token as i32));
        plan.wants.push(want_logits);
        plan.control.push(segment.control.clone());
    }
    control::tap_layout(&plan.wants, plan.taps).map_err(refused)?;
    if plan.tokens.len() > spec::MAX_PASS_TOKENS as usize {
        return Err(refused(format!(
            "the pass holds {} tokens, but the Qwen4 engine takes at most {}; split the pass",
            plan.tokens.len(),
            spec::MAX_PASS_TOKENS
        )));
    }
    Ok(plan)
}

impl Engine for Qwen4Engine {
    fn identity(&self) -> Identity {
        self.worker.spec().identity.clone()
    }

    fn limits(&self) -> Limits {
        self.worker.spec().limits.clone()
    }

    fn pass(&mut self, segments: &[Segment], taps: &[Tap]) -> Result<PassOut, PassError> {
        if segments.is_empty() {
            return Err(self.failed("a pass needs at least one segment".to_owned()));
        }
        if let Err(message) = nagaya_abi::refuse_decode_rows(segments) {
            return Err(self.failed(format!("nothing ran: {message}")));
        }
        let max_segments = self.limits().max_segments as usize;
        if segments.len() > max_segments {
            return Err(self.failed(format!(
                "a pass holds {} segments, but this Qwen4 pool takes at most {max_segments}; split the pass",
                segments.len(),
            )));
        }
        let mut contexts = Vec::with_capacity(segments.len());
        for (index, segment) in segments.iter().enumerate() {
            let Some(id) = self.context(segment.state) else {
                return Err(self.failed(format!("segment {index}: {:?} is not in this engine", segment.state)));
            };
            let n = match self.worker.n(id) {
                Ok(n) => u64::from(n),
                Err(error) => return Err(self.failed(format!("segment {index}: {error}"))),
            };
            contexts.push(SegmentContext { id, n });
        }
        let plan = match plan_pass(segments, taps, &contexts) {
            Ok(plan) => plan,
            Err(error) => return Err(self.failed(error.message)),
        };

        let want_logits = plan.want_logits();
        let reply = match self.worker.pass(PassRequest {
            contexts: plan.contexts,
            lens: plan.lens,
            tokens: plan.tokens,
            want_logits,
            wants: plan.wants.clone(),
            control: plan.control,
            taps: plan.taps,
            latent_rows: plan.latent_rows,
        }) {
            Ok(reply) => reply,
            Err(PassProblem { message, poison }) => {
                self.last_error = Some(message.clone());
                return Err(PassError {
                    kind: if poison {
                        PassErrorKind::Ran(PassStatus::Poison)
                    } else {
                        PassErrorKind::Refused
                    },
                    message,
                });
            }
        };

        let mut outputs = Vec::new();
        if let Some(bytes) = reply.logits {
            let row = spec::VOCAB as usize * 4;
            match logit_outputs(&bytes, &plan.wants, row) {
                Ok(found) => outputs = found,
                Err(error) => {
                    self.last_error = Some(error.message.clone());
                    return Err(error);
                }
            }
        }
        match tap_outputs(reply.taps, &plan.wants, plan.taps) {
            Ok(found) => outputs.extend(found),
            Err(error) => {
                self.last_error = Some(error.message.clone());
                return Err(error);
            }
        }
        self.last_error = None;
        Ok(PassOut {
            status: PassStatus::Ok,
            ms: reply.ms.max(0.0).round() as u64,
            outputs,
        })
    }

    fn last_error(&self) -> Option<String> {
        self.last_error.clone()
    }

    fn parts(&mut self) -> Option<&mut dyn Parts> {
        Some(self)
    }

    fn coverage(&mut self) -> Option<&mut dyn Coverage> {
        Some(self)
    }

    fn seal(&mut self) -> Option<&mut dyn Seal> {
        Some(self)
    }

    fn slots(&mut self) -> Option<&mut dyn Slots> {
        Some(self)
    }

    fn control(&mut self) -> Option<&mut dyn Control> {
        Some(self)
    }
}

impl Control for Qwen4Engine {
    fn control_write(&mut self, index: u32, bytes: &[u8]) -> Result<(), String> {
        let result = self.worker.control_write(index, bytes.to_vec());
        if let Err(message) = &result {
            self.last_error = Some(message.clone());
        }
        result
    }
}

impl Parts for Qwen4Engine {
    fn part_read(&mut self, state: State, part: usize, out: &mut [u8]) -> Result<(), PartError> {
        let Some(id) = self.context(state) else {
            self.last_error = Some(format!("{state:?} is not in this engine"));
            return Err(PartError::Refused);
        };
        match self.worker.read(id, part, out.len()) {
            Ok(bytes) => {
                if bytes.len() != out.len() {
                    self.last_error = Some(format!(
                        "part {part} gave {} bytes; the buffer holds {}",
                        bytes.len(),
                        out.len()
                    ));
                    return Err(PartError::Failed);
                }
                out.copy_from_slice(&bytes);
                Ok(())
            }
            Err(Call::Refused(message)) => {
                self.last_error = Some(message);
                Err(PartError::Refused)
            }
            Err(Call::Failed(message)) => {
                self.last_error = Some(message);
                Err(PartError::Failed)
            }
            Err(Call::Ok) => {
                self.last_error = Some("the read reply was empty".to_owned());
                Err(PartError::Failed)
            }
        }
    }

    fn part_write(&mut self, state: State, part: usize, bytes: &[u8]) -> WriteResult {
        let Some(id) = self.context(state) else {
            self.last_error = Some(format!("{state:?} is not in this engine"));
            return WriteResult::Refused;
        };
        let call = self.worker.write(id, part, bytes.to_vec());
        self.write_result(call)
    }

    fn cells_read(&mut self, state: State, part: usize, from: u64, n: u64, out: &mut [u8]) -> Result<(), PartError> {
        if let Err(message) = spec::whole_read_problem(part, from, n, out.len()) {
            self.last_error = Some(message);
            return Err(PartError::Refused);
        }
        self.part_read(state, part, out)
    }

    fn cells_write(&mut self, state: State, part: usize, from: u64, n: u64, bytes: &[u8]) -> WriteResult {
        if let Err(message) = write_from(from) {
            self.last_error = Some(message);
            return WriteResult::Refused;
        }
        let Some(id) = self.context(state) else {
            self.last_error = Some(format!("{state:?} is not in this engine"));
            return WriteResult::Refused;
        };
        if n > u64::from(u32::MAX) {
            self.last_error = Some(format!(
                "{n} rows do not fit the 32-bit count of the Qwen4 engine; read fewer rows"
            ));
            return WriteResult::Refused;
        }
        let call = self.worker.cells_write(id, part, n as u32, bytes.to_vec());
        self.write_result(call)
    }

    fn set_n(&mut self, state: State, n: u64) -> WriteResult {
        let Some(id) = self.context(state) else {
            self.last_error = Some(format!("{state:?} is not in this engine"));
            return WriteResult::Refused;
        };
        if n > u64::from(u32::MAX) {
            self.last_error = Some(format!(
                "{n} tokens do not fit the 32-bit count of the Qwen4 engine; read fewer tokens"
            ));
            return WriteResult::Refused;
        }
        let call = self.worker.set_n(id, n as u32);
        self.write_result(call)
    }
}

impl Slots for Qwen4Engine {
    fn slot_high(&self, slot: SlotId) -> u64 {
        let Some(id) = self.context(State::Slot(slot)) else {
            return 0;
        };
        match self.worker.n(id) {
            Ok(n) => u64::from(n),
            Err(error) => panic!("cannot read token count of Qwen4 slot {slot}: {error}"),
        }
    }

    fn slot_clear(&mut self, slot: SlotId) -> WriteResult {
        let Some(id) = self.context(State::Slot(slot)) else {
            self.last_error = Some(format!("slot {slot} has no context in this engine"));
            return WriteResult::Refused;
        };
        let call = self.worker.clear(id);
        if matches!(call, Call::Failed(_)) {
            self.states[slot as usize] = None;
        }
        self.write_result(call)
    }
}

impl Coverage for Qwen4Engine {
    fn coverage(&self, _state: State, part: PartId, bytes: &[u8]) -> CoverageSpan {
        spec::coverage_of(part, bytes.len())
    }

    fn fits(&self, coverage: &CoverageSpan, slot: SlotId) -> Result<(), String> {
        spec::fits_in(coverage, slot, &self.classes)
    }
}

impl Seal for Qwen4Engine {
    fn seal(&mut self, state: State) -> Result<(), SealError> {
        let Some(id) = self.context(state) else {
            self.last_error = Some(format!("{state:?} is not in this engine"));
            return Err(SealError::Refused);
        };
        match self.worker.seal(id) {
            Call::Ok => Ok(()),
            Call::Refused(message) => {
                self.last_error = Some(message);
                Err(SealError::Refused)
            }
            Call::Failed(message) => {
                self.last_error = Some(message);
                Err(SealError::Failed)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use nagaya_abi::{ControlItem, ControlOp, OutputsWanted, PassErrorKind, Segment, SegmentInputs, State};

    use super::{SegmentContext, plan_pass, write_from};
    use crate::spec;

    fn token_segment(tokens: &[u32], start: u64) -> Segment {
        Segment {
            decode_rows: false,
            control: Vec::new(),
            state: State::Slot(0),
            inputs: SegmentInputs::Tokens(tokens.to_vec()),
            positions: (start..start + tokens.len() as u64).collect(),
            meta: Vec::new(),
            outputs: OutputsWanted::default(),
            layer_loop: None,
            cycles: None,
        }
    }

    #[test]
    fn write_from_nonzero_is_refused() {
        assert_eq!(write_from(0), Ok(()));
        assert!(write_from(1).unwrap_err().contains("rows from 0"));
    }

    #[test]
    fn plan_pass_refuses_bad_positions_tokens_and_control_before_launch() {
        let contexts = [SegmentContext { id: 0, n: 3 }];
        let bad_pos = token_segment(&[11, 12], 4);
        let err = plan_pass(&[bad_pos], &[], &contexts).unwrap_err();
        assert_eq!(err.kind, PassErrorKind::Refused);
        assert!(err.message.contains("appends at 3"));

        let bad_tok = token_segment(&[spec::VOCAB], 3);
        let err = plan_pass(&[bad_tok], &[], &contexts).unwrap_err();
        assert_eq!(err.kind, PassErrorKind::Refused);
        assert!(err.message.contains("past the vocabulary"));

        let mut bad_ctrl = token_segment(&[11], 3);
        bad_ctrl.control = vec![ControlItem {
            index: 0,
            op: ControlOp::Add,
            strength: 1.0,
            layers: Some(vec![(40, 1.0)]),
        }];
        let err = plan_pass(&[bad_ctrl], &[], &contexts).unwrap_err();
        assert_eq!(err.kind, PassErrorKind::Refused);
        assert!(err.message.contains("layer 40"));

        let mut bad_cycles = token_segment(&[11], 3);
        bad_cycles.cycles = Some(2);
        let err = plan_pass(&[bad_cycles], &[], &contexts).unwrap_err();
        assert_eq!(err.kind, PassErrorKind::Refused);
        assert!(err.message.contains("layer_loops or cycles"));
    }

    #[test]
    fn plan_pass_accepts_latent_tokens_and_rows_and_tracks_pass_row_offset() {
        let contexts = [SegmentContext { id: 0, n: 2 }, SegmentContext { id: 1, n: 5 }];
        let seg0 = token_segment(&[11, 12], 2);
        let row: Vec<f32> = (0..spec::EMBD as usize).map(|i| i as f32 * 0.01).collect();
        let bytes: Vec<u8> = row.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut meta = Vec::with_capacity(crate::media::RECORD_BYTES);
        meta.extend(crate::media::LATENT_KIND.to_le_bytes());
        meta.extend(1u32.to_le_bytes());
        meta.extend(5u64.to_le_bytes());
        meta.extend(spec::EMBD.to_le_bytes());
        meta.extend([0u8; 12]);
        let seg1 = Segment {
            decode_rows: false,
            control: Vec::new(),
            state: State::Slot(1),
            inputs: SegmentInputs::TokensAndRows {
                tokens: vec![crate::media::LATENT_PLACEHOLDER],
                rows: bytes,
            },
            positions: vec![5],
            meta,
            outputs: OutputsWanted::default(),
            layer_loop: None,
            cycles: None,
        };
        let plan = plan_pass(&[seg0, seg1], &[], &contexts).expect("valid latent pass");
        assert_eq!(plan.latent_rows.len(), 1);
        assert_eq!(plan.latent_rows[0].pass_row, 2);
        assert_eq!(plan.latent_rows[0].values, row);

        let mut rows_only = token_segment(&[11], 2);
        rows_only.inputs = SegmentInputs::Rows(vec![0u8; 16]);
        let err = plan_pass(&[rows_only], &[], &[contexts[0]]).unwrap_err();
        assert_eq!(err.kind, PassErrorKind::Refused);
    }
}
