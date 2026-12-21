//! The drafts capability of the engine (`nagaya_abi::Drafts`; DFlash2 design 1, 6.1; stage d2).
//!
//! - `rewind` is the engine's rewind of stage (b) (`Inkling2Sm121Engine::rewind`).
//! - `draft` is the drafter launch of stage c3 (`Inkling2Sm121Engine::draft_block`): the commit of the rows that wait,
//!   then the draft of the block. The capability adds two checks around it: the slot runs the cycles that the drafter
//!   reads, and the launch gave `max_k` drafts and confidences.

use nagaya_abi::{DraftError, DraftOut, Drafts, State, WriteResult};

use super::Inkling2Sm121Engine;
use crate::spec::{DRAFT_MAX_K, TAP_CYCLES};

/// The most drafts of one call (DFlash2 design 4.1: a block of 8 rows, the anchor and 7 masks).
const MAX_K: usize = DRAFT_MAX_K as usize;

// A verify pass of `MAX_K + 1` rows runs in decode order (`Pass::run_verify` takes at most `MAX_BATCH_ROWS`), and the
// drafter launch reads back exactly `MAX_K` drafts.
const _: () = assert!(MAX_K < crate::pass::batch::MAX_BATCH_ROWS);
const _: () = assert!(MAX_K == nagaya_mk_cuda::protocol::DRAFT_STEPS);

impl Drafts for Inkling2Sm121Engine {
    /// The rewind of stage (b): at most one block of 8 rows back from the end of the farthest pass since the last clear
    /// or restore (`crate::rewind`).
    fn rewind(&mut self, state: State, n: u64) -> WriteResult {
        Inkling2Sm121Engine::rewind(self, state, n)
    }

    fn draft(&mut self, state: State, anchor: u32) -> Result<DraftOut, DraftError> {
        self.guard();
        self.last_error = None;
        // The drafter reads the taps of passes at 3 cycles (`limits().drafts.cycles`): a slot fed at another count of
        // cycles is refused, with nothing changed.
        if let Some(slot) = self.held.slot(state)
            && let Some(cycles) = self.held.cycles[slot]
            && cycles != TAP_CYCLES
        {
            let message = format!(
                "slot {slot} holds positions of {cycles} cycles; the drafter reads the passes at {TAP_CYCLES} cycles"
            );
            self.last_error = Some(message.clone());
            return Err(DraftError::Refused(message));
        }
        let out = self.draft_block(state, anchor)?;
        // The ABI promises `max_k` drafts with confidences in [0, 1]. Drafts that break it mean nothing: the call fails,
        // and the drafter's context of the slot restarts at its count, as after a failed launch.
        if out.tokens.len() != MAX_K
            || out.confidence.len() != MAX_K
            || out.confidence.iter().any(|c| !(0.0..=1.0).contains(c))
        {
            let message = format!(
                "the drafter gave {} drafts and the confidences {:?}; the engine declares {MAX_K} of each, in [0, 1]. \
                 This is a defect of the engine: report it",
                out.tokens.len(),
                out.confidence
            );
            let slot = self.held.slot(state).expect("draft_block found the slot");
            let n = self.held.n[slot];
            if let Some(context) = self.held.drafts.as_mut() {
                context.draft_failed(slot, n);
            }
            self.last_error = Some(message.clone());
            return Err(DraftError::Failed(message));
        }
        Ok(out)
    }
}
