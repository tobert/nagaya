//! The device bytes of the drafter, with no GPU (DFlash2 design 5.4, 6.3): the plan's `drafter` term, and the layouts
//! of the commit's buffers that `commit::Drafter::open` allocates from.
//!
//! `Drafter::open` allocates, on the device: the weights (`weights::DrafterWeights`, each tensor of
//! `config::tensors` as uploaded, the repacked ones with no added byte, and the 64 `f64` of RoPE), the context rings
//! of the slots (`DRAFT_RING_BYTES` each), and its work: the ring (its descriptors, its scoreboard and its scratch of
//! the commit's and the draft's matmuls), the params block, the task tables, the buffers of a draft, the result block
//! and the commit's work buffer for `max_rows` rows. The ring also holds a pinned host copy of its descriptors (the
//! plan's `pinned` term) and the stats of each block of a launch, 24 bytes a multiprocessor (1,152 on the GB10), which
//! the plan leaves out, as it does for the trunk's ring (Proposed). A drafter opened with `Drafter::open_profiled` (the
//! cost tests) also holds a profile buffer of 2,359,296 bytes on the GB10; the engine never opens one, so the plan does
//! not count it.

use nagaya_mk_cuda::protocol::{
    DRAFT_RING_BYTES, DraftParams, DraftResult, MkTaskTable, RING_DEV_BYTES, SCOREBOARD_WORDS,
};
use nagaya_mk_cuda::repack::MatmulShape;

use super::config::{HEAD_DIM, KV_WIDTH, LAYERS, TAPS};
use super::draft::{BlockLayout, DraftScratch, TABLES};
use crate::spec::HIDDEN;

/// The work buffer of a commit, in bytes from its start: the 4 `fc` outputs, `ctx`, its row factors, and the 5 K/V
/// matmul outputs, each for `max_rows` rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WorkLayout {
    pub max_rows: usize,
}

impl WorkLayout {
    /// The output of the `fc` part `j` (`f32`, rows of 2304).
    pub fn fc_out(&self, j: usize) -> usize {
        j * self.max_rows * HIDDEN * 4
    }
    pub fn ctx(&self) -> usize {
        self.fc_out(TAPS)
    }
    pub fn ctx_rf(&self) -> usize {
        self.ctx() + self.max_rows * HIDDEN * 4
    }
    /// The output of the K/V matmul of layer `l` (`f32`, rows of 2048: the keys, then the values). 16-byte aligned, as
    /// `OP_DF_KV` loads `float4`.
    pub fn kv_out(&self, l: usize) -> usize {
        (self.ctx_rf() + self.max_rows * 4).next_multiple_of(256) + l * self.max_rows * KV_WIDTH * 4
    }
    pub fn bytes(&self) -> usize {
        self.kv_out(LAYERS)
    }
}

/// The scratch of the matmuls of a commit, in floats from the start of the ring's scratch: each matmul has its own
/// counters and partials, so the 4 `fc` parts, and the 5 K/V matmuls, run side by side.
pub fn commit_scratch_offsets(max_rows: usize) -> Result<(Vec<usize>, usize), String> {
    let fc = MatmulShape::new(HIDDEN, HIDDEN)?.scratch_floats(max_rows);
    let kv = MatmulShape::new(KV_WIDTH, HIDDEN)?.scratch_floats(max_rows);
    let mut at = 0;
    let mut out = Vec::new();
    for size in std::iter::repeat_n(fc, TAPS).chain(std::iter::repeat_n(kv, LAYERS)) {
        out.push(at);
        at += size.next_multiple_of(64);
    }
    Ok((out, at))
}

/// The scratch of the drafter's ring for commits of up to `max_rows` rows: the commit's, then the draft's
/// (`DraftScratch`, from the next multiple of 64 floats). `Drafter::open` sizes its ring with it.
pub fn draft_scratch(max_rows: usize) -> Result<DraftScratch, String> {
    let (_, commit_floats) = commit_scratch_offsets(max_rows)?;
    DraftScratch::new(commit_floats.next_multiple_of(64))
}

/// The bytes of a buffer of `bytes` bytes as `Dev::alloc` takes them (at least 16).
const fn dev(bytes: usize) -> u64 {
    (if bytes < 16 { 16 } else { bytes }) as u64
}

/// The device bytes of the drafter's weights: each tensor of `config::tensors` (a repack moves values and adds no byte,
/// `the_repacks_add_no_byte`), and the 64 inverse frequencies of RoPE in `f64`. 989,967,360 bytes.
pub fn weight_bytes() -> u64 {
    let tensors: u64 = super::config::tensors()
        .iter()
        .map(|(_, shape)| dev(shape.iter().product::<usize>() * 2))
        .sum();
    tensors + dev(HEAD_DIM / 2 * 8)
}

/// The bytes of the drafter's context rings for `slots` slots: 47,185,920 a slot (5 layers, K and V, 8 heads, 2,304
/// rows of 128 `bf16`).
pub fn ring_bytes(slots: usize) -> u64 {
    slots as u64 * DRAFT_RING_BYTES as u64
}

/// The device bytes of the drafter's work for commits of up to `max_rows` rows: its ring (descriptors, scoreboard and
/// scratch), the params block, the task tables, the buffers of a draft, the result block and the commit's work buffer.
/// `max_rows` is the engine's `max_block`, 1 to 512 after `Config::check`; the function does not check it.
pub fn work_bytes(max_rows: usize) -> u64 {
    // The shapes are constants and the start is a multiple of 64 floats, so this cannot fail.
    let scratch = draft_scratch(max_rows).expect("the drafter's matmuls have fixed shapes that fill their tiles");
    // `Ring::new` allocates these three directly, with no floor of 16 bytes.
    let ring = (RING_DEV_BYTES + SCOREBOARD_WORDS * 4 + scratch.end.max(1) * 4) as u64;
    ring + dev(std::mem::size_of::<DraftParams>())
        + dev(TABLES * std::mem::size_of::<MkTaskTable>())
        + dev(BlockLayout::new().bytes)
        + dev(std::mem::size_of::<DraftResult>())
        + dev(WorkLayout { max_rows }.bytes())
}

/// The device bytes of a drafter (the plan's `drafter` term), by what holds them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DrafterBytes {
    pub weights: u64,
    pub rings: u64,
    pub work: u64,
}

impl DrafterBytes {
    /// The bytes of a drafter of an engine with `slots` slots and blocks of up to `max_rows` rows.
    pub fn of(slots: usize, max_rows: usize) -> Self {
        Self {
            weights: weight_bytes(),
            rings: ring_bytes(slots),
            work: work_bytes(max_rows),
        }
    }

    pub fn total(&self) -> u64 {
        self.weights + self.rings + self.work
    }
}

/// The pinned host bytes of the drafter: the host copy of its ring's descriptors.
pub const PINNED_BYTES: u64 = RING_DEV_BYTES as u64;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::drafter::config::{INTERMEDIATE, QKV_ROWS, SELECTOR_RANK};

    #[test]
    fn the_work_buffers_do_not_overlap_and_the_kv_outputs_are_16_byte_aligned() {
        let w = WorkLayout { max_rows: 512 };
        assert_eq!(w.fc_out(1), 512 * 2304 * 4);
        assert_eq!(w.ctx_rf(), 5 * 512 * 2304 * 4);
        assert!(w.kv_out(0) >= w.ctx_rf() + 512 * 4);
        for l in 0..LAYERS {
            assert_eq!(w.kv_out(l) % 16, 0);
        }
        assert_eq!(w.bytes(), w.kv_out(0) + 5 * 512 * 2048 * 4);
        let (offsets, total) = commit_scratch_offsets(512).unwrap();
        assert_eq!(offsets.len(), 9);
        assert!(offsets.windows(2).all(|p| p[0] < p[1]));
        assert_eq!(
            total,
            offsets[8]
                + MatmulShape::new(2048, 2304)
                    .unwrap()
                    .scratch_floats(512)
                    .next_multiple_of(64)
        );
        assert_eq!(
            draft_scratch(512).unwrap().layer_matmuls[0][0],
            total.next_multiple_of(64)
        );
    }

    /// Each matrix that the open repacks takes the bytes of its `bf16` rows, so the weights on the device are the bytes
    /// of the file's tensors.
    #[test]
    fn the_repacks_add_no_byte() {
        let conv = 2 * 2 * (HIDDEN / super::super::config::CONV_GROUP);
        for (n, k) in [
            (HIDDEN, HIDDEN),
            (QKV_ROWS, HIDDEN),
            (HIDDEN, 32 * HEAD_DIM),
            (2 * INTERMEDIATE, HIDDEN),
            (HIDDEN, INTERMEDIATE),
            (conv, HIDDEN),
            (SELECTOR_RANK, HIDDEN),
        ] {
            assert_eq!(MatmulShape::new(n, k).unwrap().packed_bytes(), n * k * 2, "[{n}, {k}]");
        }
    }

    /// The numbers of the plan's `drafter` term (DFlash2 design 5.4: about 990 MB of weights, 47.2 MB a slot and
    /// 0.1 GB of work at 512 rows). The kernels read these buffers, so the numbers are pinned here.
    #[test]
    fn the_drafter_bytes_are_pinned() {
        assert_eq!(weight_bytes(), 989_966_848 + 512);
        assert_eq!(ring_bytes(1), 47_185_920);
        assert_eq!(ring_bytes(4), 4 * 47_185_920);
        let commit = WorkLayout { max_rows: 512 }.bytes() as u64;
        assert_eq!(commit, 23_595_008 + 20_971_520);
        // The ring's scratch: the commit's matmuls of 512 rows, then the draft's (the head's partials of 200,064
        // columns dominate it at 8 rows).
        assert_eq!(draft_scratch(512).unwrap().end, 39_927_168);
        assert_eq!(draft_scratch(8).unwrap().end, 10_509_696);
        assert_eq!(BlockLayout::new().bytes, 13_112_832);
        let fixed = RING_DEV_BYTES as u64 + SCOREBOARD_WORDS as u64 * 4 + 64 + TABLES as u64 * 128 + 13_112_832 + 64;
        assert_eq!(fixed, 262_144 + 16_388 + 64 + 5_248 + 13_112_832 + 64);
        assert_eq!(work_bytes(512), fixed + 39_927_168 * 4 + commit);
        assert_eq!(work_bytes(512), 217_671_940);
        assert_eq!(work_bytes(8), fixed + 10_509_696 * 4 + 696_576);
        assert_eq!(work_bytes(8), 56_132_100);
        // The engine of the GB10 profile: 4 slots and blocks of 512 rows.
        let four = DrafterBytes::of(4, 512);
        assert_eq!(four.total(), 989_967_360 + 4 * 47_185_920 + 217_671_940);
        assert_eq!(four.total(), 1_396_382_980);
        assert_eq!(PINNED_BYTES, RING_DEV_BYTES as u64);
    }
}
