//! The rules of a rewind: how far back the token count of a slot can go after a block of drafts.
//!
//! A row writes three kinds of state, and each is keyed by its position: the rows of a full plane, the rows of a sliding
//! ring (`position % RING_ALLOC`), and the raw rows of the 4 conv streams (`position % CONV_RING`). So a refused draft
//! needs no save and no re-run: the slot goes back by lowering its count. The next pass writes over the refused rows
//! before it reads them, and no read or export reaches a row above the count.
//!
//! The bound. A rewind may reach the count `to` when `to + MAX_REWIND >= top`, where `top` is the end of the farthest
//! pass since the last clear or restore. The bound is on `top`, not on the count: two rewinds in a row must not walk
//! back further than one block, because the refused rows of the first block stay in the rings.
//! - Conv ring. The next pass reads the raw rows of `to - 3 .. to`. The highest refused position is `top - 1 <= to + 7`,
//!   which lies below `to - 3 + CONV_RING = to + 13`, so no refused row shares a ring row with a row that is read.
//! - Sliding ring. A refused row at `q < top` overwrites the row of `q - RING_ALLOC`, which is below the exported range
//!   `[to - RING_ROWS, to)` because `RING_ALLOC - RING_ROWS = 256 >= MAX_REWIND`.
//! - A restore writes the conv rows of `n - 3 .. n` only, so a rewind does not go below the restored count (`floor`).
//!
//! K <= 7 revision (Proposed, 2026-11-30): a block has up to 8 rows (the anchor and up to 7 drafts of DFlash2). The ring
//! must hold the 3 rows before the block and the 8 rows of the block without overlap, so `CONV_RING >= 8 + 3 = 11`,
//! and 16 is the next power of two (`& 15` in the kernels).

use crate::spec::{CONV_RING, RING_ALLOC, RING_ROWS};

/// The most rows a rewind takes back: one block of an anchor and up to 7 drafts.
pub const MAX_REWIND: u64 = 8;

const _: () = assert!(
    CONV_RING >= MAX_REWIND as usize + 3,
    "the conv ring holds 3 old rows and a refused block"
);
const _: () = assert!(
    CONV_RING.is_power_of_two(),
    "the kernels index the conv ring with a mask"
);
const _: () = assert!(
    RING_ALLOC - RING_ROWS >= MAX_REWIND as usize,
    "refused rows stay outside the export"
);

/// The ring row of the raw conv row of `position`. A position below 0 is the zero history before the first token.
pub const fn conv_ring_row(position: i64) -> usize {
    position.rem_euclid(CONV_RING as i64) as usize
}

/// A conv ring of `width` columns whose rows of the positions `pos0 - 3 .. pos0` hold `state` (3 rows, oldest first) and
/// whose other rows hold `fill`: the device form of a 3-row state before a block at `pos0`. A test of an op fills the
/// other rows with a value that a wrong read cannot hide.
pub fn ring_with_state<T: Copy>(state: &[T], width: usize, pos0: usize, fill: T) -> Vec<T> {
    assert_eq!(state.len(), 3 * width, "a conv state holds 3 rows of {width} values");
    let mut ring = vec![fill; CONV_RING * width];
    for (j, row) in state.chunks(width).enumerate() {
        let at = conv_ring_row(pos0 as i64 - 3 + j as i64) * width;
        ring[at..at + width].copy_from_slice(row);
    }
    ring
}

/// The 3 rows of the positions `position - 3 .. position` of a conv ring of `width` columns, oldest first.
pub fn state_of_ring<T: Copy>(ring: &[T], width: usize, position: usize) -> Vec<T> {
    assert_eq!(
        ring.len(),
        CONV_RING * width,
        "a conv ring holds {CONV_RING} rows of {width} values"
    );
    (0..3)
        .flat_map(|j| {
            let at = conv_ring_row(position as i64 - 3 + j) * width;
            ring[at..at + width].iter().copied()
        })
        .collect()
}

/// The whole conv ring of `width` columns in the order of the positions `end - CONV_RING .. end`, oldest first. A test
/// compares it with the host rows of those positions: those of the block, the 3 rows of the state before it, and the
/// fill of the rows that hold no state.
pub fn ring_tail<T: Copy>(ring: &[T], width: usize, end: usize) -> Vec<T> {
    assert_eq!(
        ring.len(),
        CONV_RING * width,
        "a conv ring holds {CONV_RING} rows of {width} values"
    );
    (0..CONV_RING as i64)
        .flat_map(|j| {
            let at = conv_ring_row(end as i64 - CONV_RING as i64 + j) * width;
            ring[at..at + width].iter().copied()
        })
        .collect()
}

/// The ring rows that a block of `rows` rows at `pos0` writes: those of its last `min(rows, CONV_RING)` positions.
pub fn ring_rows_written(pos0: usize, rows: usize) -> Vec<usize> {
    (pos0 + rows.saturating_sub(CONV_RING)..pos0 + rows)
        .map(|p| conv_ring_row(p as i64))
        .collect()
}

/// How far back a slot can go: the end of the farthest pass and the restored count, since the last clear or restore.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Reach {
    /// The end of the farthest pass (the count after it), or the restored count.
    pub top: u64,
    /// The least count a rewind may reach: the restored count, or 0.
    pub floor: u64,
}

impl Reach {
    /// The reach of an empty slot.
    pub fn cleared() -> Self {
        Self::default()
    }

    /// The reach after a restore of `n` positions: the ring holds the conv rows of `n - 3 .. n` only.
    pub fn restored(n: u64) -> Self {
        Self { top: n, floor: n }
    }

    /// Take a pass that ended at the count `end`.
    pub fn ran(&mut self, end: u64) {
        self.top = self.top.max(end);
    }

    /// Check a rewind of a slot that holds `n` tokens to `to` tokens. The message says which rule breaks.
    pub fn check(&self, n: u64, to: u64) -> Result<(), String> {
        if to > n {
            return Err(format!(
                "the slot holds {n} tokens, and the rewind names {to}. A rewind only lowers the count; run a pass instead"
            ));
        }
        if to < self.floor {
            return Err(format!(
                "the slot was restored at {} tokens, and the rewind names {to}. The ring holds the conv rows of the \
                 restored count only; restore an earlier snapshot instead",
                self.floor
            ));
        }
        if to + MAX_REWIND < self.top {
            return Err(format!(
                "the rows of the slot reach {} tokens, and the rewind names {to}: a rewind takes back at most {MAX_REWIND} \
                 rows, because the conv ring keeps {CONV_RING} rows. Rewind to {} tokens or more",
                self.top,
                self.top.saturating_sub(MAX_REWIND).max(self.floor)
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_ring_row_of_a_position_wraps_at_16_and_below_zero() {
        assert_eq!(CONV_RING, 16);
        assert_eq!(conv_ring_row(0), 0);
        assert_eq!(conv_ring_row(15), 15);
        assert_eq!(conv_ring_row(16), 0);
        assert_eq!(conv_ring_row(17), 1);
        assert_eq!(conv_ring_row(4_097), 1);
        // The zero history before the first token: positions -3, -2, -1 are the rows 13, 14, 15.
        assert_eq!([-3, -2, -1].map(conv_ring_row), [13, 14, 15]);
    }

    /// For every block of up to 8 rows at `pos0` in 0..40 and every accepted count, the 3 rows the next pass reads
    /// are held: no row of the block that a rewind takes back shares a ring row with them, and a read below position
    /// 0 hits a ring row that no write since the clear reached (rows 13 to 15 stay zero).
    #[test]
    fn a_refused_block_never_overwrites_the_rows_that_the_next_pass_reads() {
        for pos0 in 0..40i64 {
            for k in 1..=7i64 {
                for a in 0..=k {
                    let m = pos0 + a + 1;
                    let written: Vec<i64> = (0.max(pos0 - 16)..pos0 + k + 1).collect();
                    for read in m - 3..m {
                        let row = conv_ring_row(read);
                        // The latest write of this ring row is the read position itself, or none (the zero history).
                        let latest = written.iter().rev().find(|p| conv_ring_row(**p) == row);
                        match latest {
                            Some(p) => assert_eq!(
                                *p, read,
                                "pos0 {pos0} K {k} a {a}: position {p} overwrote the ring row of {read}"
                            ),
                            None => assert!(read < 0, "pos0 {pos0} K {k} a {a}: position {read} was never written"),
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn a_state_goes_into_the_ring_rows_of_its_positions_and_back() {
        let state: Vec<u32> = (1..=6).collect();
        // Width 2. At pos0 1 the rows are the positions -2, -1 and 0: the ring rows 14, 15 and 0.
        let ring = ring_with_state(&state, 2, 1, 0);
        assert_eq!(&ring[28..32], &[1, 2, 3, 4]);
        assert_eq!(&ring[0..2], &[5, 6]);
        assert_eq!(ring.iter().filter(|v| **v != 0).count(), 6);
        assert_eq!(state_of_ring(&ring, 2, 1), state);
        for pos0 in [0usize, 2, 3, 15, 16, 17, 4_097] {
            assert_eq!(state_of_ring(&ring_with_state(&state, 2, pos0, 0), 2, pos0), state);
        }
        let tail = ring_tail(&ring, 2, 1);
        assert_eq!(
            &tail[26..32],
            &[1, 2, 3, 4, 5, 6],
            "the last 3 positions of the tail are the state"
        );
        assert_eq!(ring_tail(&ring, 2, 17), tail, "a whole ring later is the same order");
        assert_eq!(ring_rows_written(14, 3), vec![14, 15, 0]);
        assert_eq!(ring_rows_written(0, 40), (8..16).chain(0..8).collect::<Vec<_>>());
    }

    #[test]
    fn a_rewind_goes_back_one_block_from_the_farthest_pass() {
        let mut reach = Reach::cleared();
        reach.ran(100);
        assert!(reach.check(100, 100).is_ok(), "a rewind to the count is a no-op");
        assert!(reach.check(100, 92).is_ok(), "a block of 8 rows");
        let e = reach.check(100, 91).unwrap_err();
        assert!(e.contains("at most 8"), "{e}");
        assert!(reach.check(100, 101).unwrap_err().contains("only lowers"));
        // Two rewinds in a row stay within one block of the farthest pass.
        assert!(reach.check(95, 92).is_ok());
        assert!(reach.check(92, 91).is_err());
        // A pass after the rewind moves the top only when it goes past it.
        reach.ran(97);
        assert_eq!(reach.top, 100);
        reach.ran(104);
        assert!(reach.check(104, 96).is_ok());
        assert!(reach.check(104, 95).is_err());
    }

    #[test]
    fn a_rewind_stops_at_the_restored_count() {
        let mut reach = Reach::restored(50);
        assert!(reach.check(50, 49).unwrap_err().contains("restored at 50"));
        reach.ran(54);
        assert!(reach.check(54, 50).is_ok());
        assert!(reach.check(54, 49).is_err());
        let cleared = Reach::cleared();
        assert!(cleared.check(0, 0).is_ok());
        let mut small = Reach::cleared();
        small.ran(6);
        assert!(small.check(6, 0).is_ok(), "back to the empty slot: the zero history");
    }
}
