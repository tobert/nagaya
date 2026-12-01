//! GPU gate of a rewind after a refused draft: a block of an anchor and `K` drafts (1 to 7) whose first `a` drafts are
//! right, then `Pass::rewind` to the accepted count, then 4 plain rows, gives the bits of a plain run of the same tokens.
//! Two slots of one pass hold the same prefix: slot 0 runs the plain tokens, slot 1 the drafts and the rewind. The plain
//! run has the same shape of calls: a block of `1 + K` plain tokens and the same rewind, because a call of 1 row takes
//! the 1-row path of OP_ATTN, whose sums differ from a block's (Decided 2026-11-29, spec 6.14 "Decode"). Its rows above
//! the count hold plain tokens, so only slot 1 holds refused (wrong) tokens there. The gate proves that the rewound slot
//! equals a plain run of the same shape of calls; `cuda_pass_decode` and `cuda_pass_coherence` cover the shapes. After each
//! case the test compares the logits of the 4 rows (and of the accepted rows of the block), the conv part of each of
//! the 48 states, and the exported key and value rows around the rows that a refused draft can reach: the oldest 16
//! rows of the exported range (`RING_ROWS` before the count) and the rows of the block. At the end of each group it
//! compares every exported row of every state. It does not compare raw buffers: the rows above the count and the spare
//! rows of a ring differ by design.
//!
//! The positions. A group of small positions runs, for each `pos0` in 0..16 and each `K` in 1..7, a block with every
//! draft refused (`a = 0`), from a cleared slot: the reads below position 0 must still find the zero history. The other
//! groups start at the conv ring wraps (16, 17), the window (1023, 1024), the export boundary (1535, 1536), the end of
//! the sliding plane (1791, 1792) and 4097; each runs every `(K, a)` back to back from its start, so the cases also
//! cover every residue of the conv ring. Cycles 1 and 3, and the cache formats f32, bf16 and e4m3.
//!
//! The batch. In a case with an odd `K + a`, the first 2 of the 4 plain rows run as batches of decode rows
//! (`Pass::run_batch`) of one row of each slot, right after the rewind: the rows form of PROJ, OUT_MIX and DOWN reads
//! and writes the conv ring of each row's slot at that row's position, so the rewound slot must keep the bits of the
//! plain one there too.
//!
//! `INKLING2_MODEL_DIR=<folder> NAGAYA_TEST_CARDS=<pci address> cargo test -p nagaya-mk-inkling2-sm121 --features cuda
//!  --test cuda_pass_rewind -- --test-threads=1 --nocapture`

#![cfg(feature = "cuda")]

mod common;

use std::path::PathBuf;

use nagaya_mk_cuda::attn::CacheFormat;
use nagaya_mk_cuda::driver::CudaDevice;
use nagaya_mk_inkling2_sm121::pass::step::{Pass, PassConfig};
use nagaya_mk_inkling2_sm121::pass::weights::DeviceWeights;
use nagaya_mk_inkling2_sm121::spec::{self, LOGITS, RING_ROWS, VOCAB};

/// The positions of a slot: the last group starts at 4097 and runs about 250 positions.
const SEQ: usize = 4_608;
const STATES: usize = 48;
const PLAIN_ROWS: usize = 4;
/// The plain rows that a case with an odd `k + a` runs as batches of one row of each slot, before the others.
const BATCH_ROWS: usize = 2;

fn model_dir(who: &str) -> Option<PathBuf> {
    let require = std::env::var_os("NAGAYA_REQUIRE_MODELS").is_some();
    match std::env::var_os("INKLING2_MODEL_DIR") {
        Some(d) if PathBuf::from(&d).join(spec::WEIGHTS_FILE).exists() => Some(d.into()),
        _ => {
            assert!(
                !require,
                "INKLING2_MODEL_DIR has no checkpoint and NAGAYA_REQUIRE_MODELS is set"
            );
            eprintln!("{who}: skipped, INKLING2_MODEL_DIR has no checkpoint");
            None
        }
    }
}

/// The plain token of position `p`: a fixed stream of ids spread over the vocabulary.
fn plain(p: usize) -> u32 {
    ((p as u64 * 2_654_435_761 + 12_345) % 150_000) as u32
}

/// A draft that differs from the plain token of position `p`.
fn wrong(p: usize) -> u32 {
    (plain(p) + 1 + (p as u32 % 7)) % VOCAB as u32
}

/// A watchdog: the process exits with code 2 when the guard lives longer than `limit`, so that a hung GPU does not
/// hold the lock of the card.
struct Watchdog(#[allow(dead_code)] std::sync::mpsc::Sender<()>);

fn watchdog(limit: std::time::Duration, what: &'static str) -> Watchdog {
    let (sender, receiver) = std::sync::mpsc::channel::<()>();
    std::thread::spawn(move || {
        if let Err(std::sync::mpsc::RecvTimeoutError::Timeout) = receiver.recv_timeout(limit) {
            eprintln!("{what}: no end within {limit:?}; the GPU may hang. The process exits");
            std::process::exit(2);
        }
    });
    Watchdog(sender)
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// Feed the plain tokens of `from..to` into `slot` in blocks of up to 512 rows, with no logits.
fn feed(pass: &mut Pass<'_>, slot: usize, cycles: usize, from: usize, to: usize) {
    let mut at = from;
    while at < to {
        let n = (to - at).min(512);
        let ids: Vec<u32> = (at..at + n).map(plain).collect();
        pass.run_slot(slot, cycles, &ids, &[]).unwrap_or_else(|e| panic!("{e}"));
        at += n;
    }
}

/// Bring both slots to the count `target` with the plain tokens: on from their count, or from a clear.
fn bring(pass: &mut Pass<'_>, cycles: usize, target: usize) {
    for slot in 0..2 {
        let at = pass.slots[slot].position;
        let from = if at <= target {
            at
        } else {
            pass.slots[slot].clear().unwrap();
            0
        };
        feed(pass, slot, cycles, from, target);
    }
}

/// The exported key and value rows of `slot` for the positions `from..to` of every state, each clipped to what a
/// sliding state exports.
fn cells(pass: &Pass<'_>, slot: usize, from: usize, to: usize) -> Vec<Vec<u8>> {
    let s = &pass.slots[slot];
    let n = s.position;
    let mut out = Vec::new();
    for state in 0..STATES {
        let low = if s.runs[state].window == 0 {
            from
        } else {
            from.max(n.saturating_sub(RING_ROWS))
        };
        let high = to.min(n);
        if low < high {
            out.push(s.read_cells(state, false, low, high - low).unwrap());
            out.push(s.read_cells(state, true, low, high - low).unwrap());
        }
    }
    out
}

/// The conv part of each state of `slot`.
fn convs(pass: &Pass<'_>, slot: usize) -> Vec<Vec<u8>> {
    (0..STATES)
        .map(|state| pass.slots[slot].read_conv(state).unwrap())
        .collect()
}

/// One case: a block of `1 + k` rows at the count of slot 1 whose drafts `1..=a` are right and draft `a + 1` is wrong,
/// a rewind to the accepted count, and 4 plain rows; slot 0 runs the same block with every draft right, the same rewind,
/// and the 4 rows. With an odd `k + a` the first 2 of the 4 rows are batches of one row of each slot.
fn case(pass: &mut Pass<'_>, cycles: usize, k: usize, a: usize, label: &str) {
    let pos0 = pass.slots[1].position;
    assert_eq!(pass.slots[0].position, pos0, "{label}: the slots are not aligned");
    let block: Vec<u32> = (0..=k)
        .map(|j| if j <= a { plain(pos0 + j) } else { wrong(pos0 + j) })
        .collect();
    let accepted: Vec<usize> = (0..=a).collect();
    let drafted = pass
        .run_slot(1, cycles, &block, &accepted)
        .unwrap_or_else(|e| panic!("{e}"));
    let m = pos0 + a + 1;
    pass.rewind(1, m).unwrap_or_else(|e| panic!("{label}: {e}"));
    // Slot 0 runs the same block shape with every draft right, then the same rewind: a call of 1 row would take the
    // 1-row path of OP_ATTN, whose sums differ from a block's (Decided 2026-11-29, spec 6.14 "Decode"), so the plain
    // run keeps the shape of the calls. Its rows above `m` hold plain tokens, where slot 1 holds refused ones.
    let plain_ids: Vec<u32> = (pos0..=pos0 + k).map(plain).collect();
    let want_rows = pass
        .run_slot(0, cycles, &plain_ids, &accepted)
        .unwrap_or_else(|e| panic!("{e}"));
    pass.rewind(0, m)
        .unwrap_or_else(|e| panic!("{label}: the plain slot: {e}"));
    assert_eq!(
        bits(&drafted),
        bits(&want_rows),
        "{label}: the logits of the accepted rows"
    );
    // With an odd `k + a`, the first `BATCH_ROWS` plain rows run as batches of decode rows (`Pass::run_batch`, the rows
    // form of PROJ, OUT_MIX and DOWN) that hold one row of each slot: each row reads the conv ring of its own slot at its
    // own position, so the rewound slot must give the bits of the plain one. The other rows run as one block.
    let batched = if (k + a) % 2 == 1 { BATCH_ROWS } else { 0 };
    for j in 0..batched {
        let id = plain(m + j);
        let out = pass
            .run_batch(cycles, &[(0, id), (1, id)])
            .unwrap_or_else(|e| panic!("{label}: {e}"));
        assert_eq!(
            bits(&out[LOGITS..]),
            bits(&out[..LOGITS]),
            "{label}: the logits of the batch row at {} after the rewind",
            m + j
        );
    }
    let tail: Vec<u32> = (m + batched..m + PLAIN_ROWS).map(plain).collect();
    let rows: Vec<usize> = (0..PLAIN_ROWS - batched).collect();
    let want = pass.run_slot(0, cycles, &tail, &rows).unwrap_or_else(|e| panic!("{e}"));
    let got = pass.run_slot(1, cycles, &tail, &rows).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(want.len(), (PLAIN_ROWS - batched) * LOGITS);
    assert_eq!(
        bits(&got),
        bits(&want),
        "{label}: the logits of the plain rows after the rewind"
    );
    let end = m + PLAIN_ROWS;
    let oldest = end.saturating_sub(RING_ROWS);
    for (from, to) in [(oldest, oldest + 16), (pos0, end)] {
        assert!(
            cells(pass, 1, from, to) == cells(pass, 0, from, to),
            "{label}: the exported rows {from}..{to} differ"
        );
    }
    assert!(convs(pass, 1) == convs(pass, 0), "{label}: a conv part differs");
}

/// Every exported row and conv part of the two slots are equal.
fn whole(pass: &Pass<'_>, label: &str) {
    let n = pass.slots[0].position;
    assert_eq!(pass.slots[1].position, n);
    assert!(
        cells(pass, 1, 0, n) == cells(pass, 0, 0, n) && convs(pass, 1) == convs(pass, 0),
        "{label}: an exported row or a conv part differs at the end of the group"
    );
}

fn open_pass<'d>(dev: &'d CudaDevice, weights: &'d DeviceWeights<'d>, format: CacheFormat) -> Pass<'d> {
    Pass::open(
        dev,
        weights,
        &PassConfig {
            seqs: vec![SEQ, SEQ],
            max_rows: 512,
            max_cycles: 3,
            profile: false,
            format,
        },
    )
    .unwrap_or_else(|e| panic!("{e}"))
}

#[test]
fn a_rewind_after_a_refused_draft_gives_the_bits_of_a_plain_run() {
    let Some(dir) = model_dir("cuda_pass_rewind") else {
        return;
    };
    let formats = match std::env::var("REWIND_FORMATS") {
        // For a diagnosis: "f32", "bf16" or "e4m3", comma-separated.
        Ok(list) => list
            .split(',')
            .map(|f| match f {
                "f32" => CacheFormat::F32,
                "bf16" => CacheFormat::Bf16,
                "e4m3" => CacheFormat::E4m3,
                other => panic!("REWIND_FORMATS names {other}"),
            })
            .collect(),
        Err(_) => vec![CacheFormat::F32, CacheFormat::Bf16, CacheFormat::E4m3],
    };
    let _guard = watchdog(std::time::Duration::from_secs(1500), "the rewind gate");
    for format in formats {
        let dev = common::gpu::open_cache(format);
        let weights = DeviceWeights::load(&dev, &dir, |_| {}).unwrap_or_else(|e| panic!("{e}"));
        let mut pass = open_pass(&dev, &weights, format);
        for cycles in [1usize, 3] {
            let started = std::time::Instant::now();
            let mut cases = 0;
            // The small positions: every draft refused, from a cleared slot.
            for pos0 in 0..16 {
                for k in 1..=7 {
                    for slot in &mut pass.slots {
                        slot.clear().unwrap();
                    }
                    bring(&mut pass, cycles, pos0);
                    case(
                        &mut pass,
                        cycles,
                        k,
                        0,
                        &format!("{format:?} cycles {cycles} pos0 {pos0} K {k} a 0"),
                    );
                    cases += 1;
                }
            }
            whole(&pass, &format!("{format:?} cycles {cycles}, the small positions"));
            for start in [16usize, 17, 1_023, 1_024, 1_535, 1_536, 1_791, 1_792, 4_097] {
                bring(&mut pass, cycles, start);
                for k in 1..=7 {
                    for a in 0..=k {
                        let at = pass.slots[1].position;
                        let label = format!("{format:?} cycles {cycles} group {start} at {at} K {k} a {a}");
                        case(&mut pass, cycles, k, a, &label);
                        cases += 1;
                    }
                }
                whole(&pass, &format!("{format:?} cycles {cycles}, the group at {start}"));
            }
            eprintln!(
                "cuda_pass_rewind {format:?} cycles {cycles}: {cases} cases equal the plain run, {:.1} s",
                started.elapsed().as_secs_f64()
            );
        }
    }
}

/// A rewind goes back at most one block (8 rows) from the farthest pass, also over two rewinds; a refused rewind
/// changes nothing; a poisoned slot refuses it. After two rewinds over 8 refused rows, a pass gives the bits of a plain
/// run.
#[test]
fn a_rewind_is_bounded_by_the_farthest_pass_and_a_refusal_changes_nothing() {
    let Some(dir) = model_dir("cuda_pass_rewind") else {
        return;
    };
    let _guard = watchdog(std::time::Duration::from_secs(600), "the rewind bounds");
    let dev = common::gpu::open_cache(CacheFormat::F32);
    let weights = DeviceWeights::load(&dev, &dir, |_| {}).unwrap_or_else(|e| panic!("{e}"));
    let mut pass = open_pass(&dev, &weights, CacheFormat::F32);
    feed(&mut pass, 0, 3, 0, 32);
    feed(&mut pass, 1, 3, 0, 32);
    let refused: Vec<u32> = (32..40).map(wrong).collect();
    pass.run_slot(0, 3, &refused, &[]).unwrap();
    assert!(pass.rewind(0, 31).unwrap_err().contains("at most 8"));
    assert_eq!(pass.slots[0].position, 40, "a refused rewind changes nothing");
    assert!(pass.rewind(0, 41).is_err());
    pass.rewind(0, 36).unwrap();
    assert!(pass.rewind(0, 31).is_err(), "two rewinds stay within one block of 40");
    pass.rewind(0, 32).unwrap();
    assert_eq!(pass.slots[0].position, 32);
    let tail: Vec<u32> = (32..36).map(plain).collect();
    let rows: Vec<usize> = (0..4).collect();
    let got = pass.run_slot(0, 3, &tail, &rows).unwrap();
    let want = pass.run_slot(1, 3, &tail, &rows).unwrap();
    assert_eq!(bits(&got), bits(&want), "a pass after two rewinds");
    assert!(cells(&pass, 0, 0, 36) == cells(&pass, 1, 0, 36) && convs(&pass, 0) == convs(&pass, 1));
    assert!(pass.rewind(2, 0).unwrap_err().contains("slot 2"));
    pass.slots[0].poisoned = true;
    assert!(pass.rewind(0, 32).unwrap_err().contains("poisoned"));
    pass.slots[0].clear().unwrap();
    assert!(pass.rewind(0, 0).is_ok());
}
