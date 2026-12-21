//! Which positions of a slot's context ring a draft may read, and which pass's rows wait for their commit (DFlash2 design
//! 5.2, 5.3). Host state only: the engine keeps it in `Held` and applies each event of the held record to it.
//!
//! The rules:
//! - Each trunk pass at 3 cycles leaves its rows *pending* (an engine with a drafter always exports the taps of a block
//!   at 3 cycles; a batch exports none): the tap region holds them until the next trunk pass writes over it. The engine commits them before any trunk launch (`take_flush`), or in the next drafter
//!   launch. Refused rows are committed too; the spare rows of the ring make that exact (design 5.2).
//! - A draft at position `P` reads the ring rows of `[lo, P)`, `lo = max(draft_from, P - 2047)`. The positions from
//!   `draft_from` on are rows that a commit wrote from the true taps of their position. A position below it may hold
//!   nothing, a row of another context, or a row the slot lost.
//!
//! | event | `draft_from` | pending |
//! |---|---|---|
//! | a clear, or `set_n(0)` | 0 | dropped when it is the slot's |
//! | a write of a restore | unchanged until `set_n` | dropped when it is the slot's |
//! | `set_n(n)` that ends a restore | `n` | none |
//! | a pass from position 0 | 0, then as below | |
//! | a tapped pass (3 cycles) | unchanged | its rows |
//! | an untapped pass (other cycles) | after its rows | none for it |
//! | a row of a batch (no taps) | after the row | none for it |
//! | a failed commit | the slot's count | dropped |
//! | a failed or non-finite draft | the slot's count | dropped (the launch held them; `commit_failed`) |
//! | a poisoned trunk slot | unchanged | kept, then committed before the next launch or dropped by the clear |
//!
//! The last row differs from design 5.3 ("dropped"); Proposed: keep it. The pending rows came from a pass that
//! completed, so their ring rows are true rows, and the slot refuses every call until its clear, which drops them.
//!
//! Why one interval and no tag per ring row (as inkspren's tagged ring, `docs/rocm-architecture.md:105` at 8e35492):
//! with these rules the valid range is one interval by construction.

use crate::drafter::config::WINDOW;

/// The rows of one trunk pass that wait for their commit: the slot, the position of the first row, and the count.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Pending {
    pub slot: usize,
    pub pos0: u64,
    pub rows: usize,
}

/// The context state of the drafter for every slot of the engine.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DraftContext {
    draft_from: Vec<u64>,
    pending: Option<Pending>,
}

impl DraftContext {
    /// The state of `slots` empty slots: every ring is valid from position 0 and nothing waits.
    pub fn new(slots: usize) -> Self {
        Self {
            draft_from: vec![0; slots],
            pending: None,
        }
    }

    /// The first position of `slot` whose ring row a commit wrote from its true taps (if the count passed it).
    pub fn draft_from(&self, slot: usize) -> u64 {
        self.draft_from[slot]
    }

    /// The rows that wait for their commit.
    pub fn pending(&self) -> Option<Pending> {
        self.pending
    }

    /// The first context position that a draft of `slot` at position `p` reads: `max(draft_from, p - (WINDOW - 1))`,
    /// and at most `p` (an empty context). A rewind can take the count below a start that an untapped pass or a batch
    /// set, and then the draft reads no context row.
    pub fn lo(&self, slot: usize, p: u64) -> u64 {
        self.draft_from[slot].max(p.saturating_sub(WINDOW as u64 - 1)).min(p)
    }

    fn drop_pending_of(&mut self, slot: usize) {
        if self.pending.is_some_and(|p| p.slot == slot) {
            self.pending = None;
        }
    }

    /// The slot was emptied (`slot_clear`, or `set_n(0)`).
    pub fn cleared(&mut self, slot: usize) {
        self.draft_from[slot] = 0;
        self.drop_pending_of(slot);
    }

    /// A restore wrote a part of the slot: the rows of an earlier pass of it no longer describe its context.
    pub fn wrote(&mut self, slot: usize) {
        self.drop_pending_of(slot);
    }

    /// `set_n(n)` ended a restore: the ring holds no row of the restored positions, so a draft reads from `n` on.
    pub fn restored(&mut self, slot: usize, n: u64) {
        self.draft_from[slot] = n;
        self.drop_pending_of(slot);
    }

    /// A pass of `rows` rows from `pos0` ran on `slot`. A tapped pass (a block at 3 cycles) leaves its rows pending; any
    /// other pass wrote no taps, so its positions have no ring row and a draft reads only after them.
    ///
    /// # Panics
    /// When rows are still pending: the engine commits them before every trunk launch (`take_flush`), so a pending
    /// pass here is a defect that would lose its rows.
    pub fn ran(&mut self, slot: usize, pos0: u64, rows: usize, tapped: bool) {
        assert!(
            self.pending.is_none(),
            "the rows {:?} were not committed before the next trunk pass (of slot {slot}). This is a defect of the \
             engine: report it",
            self.pending
        );
        if pos0 == 0 {
            self.draft_from[slot] = 0;
        }
        if tapped {
            self.pending = Some(Pending { slot, pos0, rows });
        } else {
            self.draft_from[slot] = pos0 + rows as u64;
        }
    }

    /// The rows that the engine must commit before the next trunk launch of any kind (a block or a batch): the launch
    /// writes over the tap region, or comes before the next draft. It takes them, so they are committed once.
    pub fn take_flush(&mut self) -> Option<Pending> {
        self.pending.take()
    }

    /// A draft of `slot` failed, or met a value that was not finite: the slot's ring may hold a bad row, so its draft
    /// reads only from its count `n` on (DFlash2 design 4.4). It does not touch the rows that wait: the engine took
    /// them into the failed launch and calls `commit_failed` for them first.
    pub fn draft_failed(&mut self, slot: usize, n: u64) {
        self.draft_from[slot] = n;
    }

    /// The commit of `pending` failed: its rows are not in the ring, so the slot's draft reads only from its count `n`.
    pub fn commit_failed(&mut self, pending: Pending, n: u64) {
        self.draft_from[pending.slot] = n;
        self.drop_pending_of(pending.slot);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_tapped_pass_waits_for_its_commit_and_the_flush_takes_it_once() {
        let mut c = DraftContext::new(2);
        c.ran(0, 0, 512, true);
        assert_eq!(
            c.pending(),
            Some(Pending {
                slot: 0,
                pos0: 0,
                rows: 512
            })
        );
        assert_eq!(c.draft_from(0), 0);
        assert_eq!(
            c.take_flush(),
            Some(Pending {
                slot: 0,
                pos0: 0,
                rows: 512
            })
        );
        assert_eq!(c.take_flush(), None);
        c.ran(0, 512, 7, true);
        assert_eq!(c.take_flush().map(|p| p.pos0), Some(512));
        assert_eq!(c.draft_from(0), 0, "tapped passes keep the context");
    }

    #[test]
    fn an_untapped_pass_or_a_batch_row_moves_the_start_after_its_rows() {
        let mut c = DraftContext::new(2);
        c.ran(1, 0, 100, true);
        c.take_flush();
        c.ran(1, 100, 4, false);
        assert_eq!((c.draft_from(1), c.pending()), (104, None));
        // A batch row is an untapped pass of one row.
        c.ran(1, 104, 1, false);
        assert_eq!(c.draft_from(1), 105);
        assert_eq!(c.draft_from(0), 0, "another slot keeps its start");
        // A pass from position 0 starts a new context.
        c.ran(1, 0, 3, true);
        assert_eq!(c.draft_from(1), 0);
    }

    /// Mutation target of the design (c1): the start after a restore is the restored count.
    #[test]
    fn a_restore_starts_the_context_at_its_count_and_drops_the_slots_pending_rows() {
        let mut c = DraftContext::new(2);
        c.ran(0, 0, 50, true);
        c.wrote(1);
        assert!(c.pending().is_some(), "a write of another slot keeps the rows");
        c.wrote(0);
        assert_eq!(c.pending(), None);
        c.restored(0, 900);
        assert_eq!(c.draft_from(0), 900);
        assert_eq!(c.lo(0, 900), 900);
        assert_eq!(c.lo(0, 5000), 5000 - 2047);
    }

    #[test]
    fn a_clear_restarts_the_context_and_drops_only_its_own_rows() {
        let mut c = DraftContext::new(3);
        c.ran(2, 0, 10, true);
        c.take_flush();
        c.ran(2, 10, 1, false);
        c.ran(1, 0, 8, true);
        c.cleared(2);
        assert_eq!(c.draft_from(2), 0);
        assert!(c.pending().is_some());
        c.cleared(1);
        assert_eq!(c.pending(), None);
    }

    #[test]
    fn a_failed_commit_starts_the_context_at_the_count() {
        let mut c = DraftContext::new(1);
        c.ran(0, 0, 16, true);
        let p = c.take_flush().unwrap();
        c.commit_failed(p, 16);
        assert_eq!(c.draft_from(0), 16);
    }

    /// A failed or non-finite draft leaves the slot's ring in doubt: its context restarts at the count.
    #[test]
    fn a_failed_draft_starts_the_context_at_the_count() {
        let mut c = DraftContext::new(2);
        c.ran(1, 0, 40, true);
        c.draft_failed(0, 12);
        assert_eq!((c.draft_from(0), c.draft_from(1)), (12, 0));
        assert!(c.pending().is_some(), "the rows of another slot still wait");
        // The host form of the draft's window is this rule.
        for (from, p) in [(0, 0), (0, 2047), (0, 2048), (12, 5), (12, 100), (12, 5000)] {
            c.draft_failed(0, from);
            assert_eq!(c.lo(0, p), crate::drafter::draft::lo_of(from, p));
        }
    }

    #[test]
    #[should_panic(expected = "were not committed")]
    fn a_pass_over_pending_rows_is_a_defect() {
        let mut c = DraftContext::new(1);
        c.ran(0, 0, 4, true);
        c.ran(0, 4, 4, true);
    }

    #[test]
    fn the_window_starts_2047_positions_back() {
        let c = DraftContext::new(1);
        assert_eq!(c.lo(0, 2047), 0);
        assert_eq!(c.lo(0, 2048), 1);
    }

    /// A rewind below a start that an untapped pass set gives an empty context, never a range past `p`.
    #[test]
    fn the_start_of_a_draft_is_never_past_its_position() {
        let mut c = DraftContext::new(1);
        c.ran(0, 0, 10, false);
        assert_eq!(c.draft_from(0), 10);
        assert_eq!(c.lo(0, 6), 6);
        assert_eq!(c.lo(0, 12), 10);
    }
}
