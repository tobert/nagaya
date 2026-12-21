//! The canary of the Qwen4 engine as pure host logic: its inputs, its passes, and its hash (spec 8.1).
//!
//! Byte layout of the canary hash (SHA-256, little-endian u32 counts and i32 token ids):
//! 1. Tag `nagaya qwen4 canary v1` (22 bytes of ASCII, no length or terminator).
//! 2. Short id count (5), then the 5 short ids.
//! 3. Long id count (300), then the 300 long ids.
//! 4. Row count (19), then the 19 SHA-256 row hashes of raw little-endian f32 logits (`VOCAB` floats each).

use std::time::Instant;

use sha2::{Digest, Sha256};

use crate::spec;
use crate::worker::Qwen4Error;

/// Text tag opening the canary hash. Any change to canary inputs bumps the version in this tag.
pub const TAG: &[u8] = b"nagaya qwen4 canary v1";

/// Number of greedy decode steps after prefill.
pub const DECODE_STEPS: usize = 8;

/// Total logits rows: 1 for context A prefill, 2 for context B prefill, and 2 per decode step.
pub const ROWS: usize = 1 + 2 + 2 * DECODE_STEPS;

const LONG_FIRST_PASS: usize = spec::MAX_PASS_TOKENS as usize;

/// Prompt `plain` from `nagaya-family-qwen4/tests/fixtures/oracle.json`.
pub const SHORT_IDS: [i32; 5] = [760, 6511, 314, 9338, 369];

/// First 300 tokens of prompt `longer` from `nagaya-family-qwen4/tests/fixtures/oracle.json`.
pub const LONG_IDS: [i32; 300] = [
    760, 37714, 24279, 12965, 506, 279, 809, 314, 279, 1500, 11, 1332, 279, 13518, 8145, 680, 1083, 13681, 793, 321,
    279, 15879, 26817, 1881, 279, 5894, 382, 13, 12851, 37119, 279, 47788, 513, 12647, 303, 279, 1248, 10679, 23586,
    11, 321, 279, 1118, 6206, 314, 281, 27155, 21780, 303, 680, 314, 279, 8981, 440, 836, 24007, 14273, 1172, 836,
    11378, 13, 2302, 14255, 836, 53768, 383, 279, 28707, 28428, 279, 5224, 63646, 11, 321, 1754, 855, 11988, 421, 780,
    1765, 9111, 4811, 513, 1332, 551, 2047, 1070, 13, 357, 60692, 23082, 45369, 383, 279, 19233, 5459, 440, 1141, 3807,
    11878, 321, 1141, 26729, 1990, 7948, 11, 321, 264, 7914, 73797, 3055, 1141, 13684, 440, 264, 628, 314, 5415, 11,
    24199, 1396, 9978, 303, 2404, 13, 271, 760, 2169, 1461, 13205, 264, 4331, 539, 279, 5817, 440, 40953, 14973, 364,
    1396, 4560, 303, 279, 18921, 13, 357, 12307, 3254, 421, 279, 4560, 369, 8318, 364, 264, 919, 13, 357, 5144, 3254,
    421, 424, 369, 5354, 364, 279, 5459, 13, 357, 1500, 3254, 421, 279, 2859, 513, 3133, 383, 424, 1381, 13, 1216,
    9967, 82, 680, 279, 14973, 440, 780, 34958, 321, 13514, 1070, 1495, 430, 279, 1834, 5601, 383, 11, 321, 279, 2859,
    32315, 506, 279, 4331, 948, 781, 1440, 11, 430, 66509, 32315, 506, 279, 12515, 13, 35254, 40951, 852, 1118, 22819,
    279, 1785, 11, 321, 18022, 682, 3397, 10660, 310, 2222, 424, 13, 271, 623, 279, 5484, 22002, 279, 324, 572, 287,
    2404, 660, 1834, 11, 321, 279, 6220, 59939, 264, 2545, 1172, 279, 8545, 14663, 13, 357, 2404, 261, 6725, 496, 4405,
    1891, 369, 3154, 264, 491, 69650, 3618, 494, 264, 2424, 314, 38486, 13, 1216, 10633, 424, 440, 1564, 56845, 1396,
    2342, 4276, 321, 20541, 310, 18022, 13, 17539, 562, 1384, 449, 79364, 16724, 704, 264, 13964,
];

/// How engine open treats the canary (spec 8.1).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CanaryCheck {
    /// Compare against `RECORDS`; a mismatch or missing record refuses open.
    Record,
    /// Run and report without comparing (used to measure a new checkpoint on the card).
    Measure,
}

/// Key of a canary record: checkpoint spot digest, `QWEN4_FAST_MM`, `QWEN4_HEAD8` and `QWEN4_KV_F16`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Key {
    /// Checkpoint digest with `spot-sha256:` prefix.
    pub checkpoint: String,
    /// Value of `QWEN4_FAST_MM`: true when unset or `1` (WMMA), false when `0` (exact F32).
    pub fast_mm: bool,
    /// Value of `QWEN4_HEAD8`: true for `1` (`int8 g128` `lm_head`), false when unset or `0` (BF16 `lm_head`).
    pub head8: bool,
    /// Value of `QWEN4_KV_F16`: true for `1` (`f16` K and V cells), false when unset or `0` (`f32` cells).
    pub kv_f16: bool,
}

impl Key {
    pub fn describe(&self) -> String {
        format!(
            "checkpoint {}, QWEN4_FAST_MM={}, QWEN4_HEAD8={}, QWEN4_KV_F16={}",
            self.checkpoint,
            u8::from(self.fast_mm),
            u8::from(self.head8),
            u8::from(self.kv_f16)
        )
    }
}

struct Record {
    checkpoint: &'static str,
    fast_mm: bool,
    head8: bool,
    kv_f16: bool,
    canary_hash: &'static str,
}

/// Recorded canary hashes measured on `gfx1151` (spec 8.1).
///
/// `fast_mm=true` re-measured on 2026-12-05 on `gfx1151` after routing narrow matrices (`n < 512`, except `hc_down`)
/// to exact `ST_MM` and enabling `ksplit=4` on `N=2048` projections (verified bit-exact across fused and unfused
/// processes); `fast_mm=false` unchanged since 2026-12-04.
const RECORDS: &[Record] = &[
    Record {
        checkpoint: "spot-sha256:c585fe85eb9b58de4e39459992cc798854afccfcba6ebd03348d7596df457b85",
        fast_mm: true,
        head8: false,
        kv_f16: false,
        canary_hash: "6d91830c138c55ed236d26683d0879d9f8eee711e71596867602a1cae3bc3055",
    },
    Record {
        checkpoint: "spot-sha256:c585fe85eb9b58de4e39459992cc798854afccfcba6ebd03348d7596df457b85",
        fast_mm: false,
        head8: false,
        kv_f16: false,
        canary_hash: "89512c1c9720c493ff041ab00525a9c761dfbe14a843690e4549dd16f12c1c8a",
    },
    // QWEN4_HEAD8=1: int8 g128 lm_head (measured on gfx1151 by two processes, 2026-12-14).
    Record {
        checkpoint: "spot-sha256:c585fe85eb9b58de4e39459992cc798854afccfcba6ebd03348d7596df457b85",
        fast_mm: true,
        head8: true,
        kv_f16: false,
        canary_hash: "f0c9bc9adbea4a222b3fd4005aa2fb973c48070b91fbbf6bb9f9b1baed4a8f61",
    },
    // QWEN4_KV_F16=1: f16 K and V cells, with the BF16 and with the int8 g128 lm_head (measured on gfx1151 by two
    // processes each, 2026-12-15).
    Record {
        checkpoint: "spot-sha256:c585fe85eb9b58de4e39459992cc798854afccfcba6ebd03348d7596df457b85",
        fast_mm: true,
        head8: false,
        kv_f16: true,
        canary_hash: "162e1d86b52d4259d32a7d7ba090b63b0f472b7b94f51e97a61ab8ad8da5f504",
    },
    Record {
        checkpoint: "spot-sha256:c585fe85eb9b58de4e39459992cc798854afccfcba6ebd03348d7596df457b85",
        fast_mm: true,
        head8: true,
        kv_f16: true,
        canary_hash: "637c87e768c76a1ba1558b36f27ac29704b483e55ba683044d8d4c035624c82e",
    },
];

/// Look up the recorded canary hash for `key`.
pub fn record(key: &Key) -> Option<&'static str> {
    lookup(RECORDS, key)
}

fn lookup(table: &[Record], key: &Key) -> Option<&'static str> {
    table
        .iter()
        .find(|line| {
            line.checkpoint == key.checkpoint
                && line.fast_mm == key.fast_mm
                && line.head8 == key.head8
                && line.kv_f16 == key.kv_f16
        })
        .map(|line| line.canary_hash)
}

const MEASURE_COMMAND: &str = "cargo test -p nagaya-mk-qwen4-gfx1151 --features hip --test hip_canary -- --nocapture";

fn no_record_error(key: &Key, measured: Option<&str>) -> Qwen4Error {
    let found = match measured {
        Some(hash) => format!(" This load measured the canary hash {hash}."),
        None => String::new(),
    };
    Qwen4Error::canary(format!(
        "this checkpoint and these settings have no canary record ({}).{found} Measure it with `{MEASURE_COMMAND}`, \
         with QWEN4_MODEL_DIR set and no other GPU client. Then add the line to RECORDS in `src/canary.rs`. \
         The commit must say that it records the bits of this checkpoint.",
        key.describe()
    ))
}

/// Canary hash for `Identity` (from `RECORDS` without touching the GPU).
pub fn identity_hash(check: CanaryCheck, key: &Key) -> Result<String, Qwen4Error> {
    match (record(key), check) {
        (Some(hash), _) => Ok(hash.to_owned()),
        (None, CanaryCheck::Measure) => Ok(String::new()),
        (None, CanaryCheck::Record) => Err(no_record_error(key, None)),
    }
}

fn mismatch_error(key: &Key, recorded: &str, report: &Report) -> Qwen4Error {
    let rows: Vec<String> = report.row_hashes.iter().map(hex).collect();
    Qwen4Error::canary(format!(
        "the canary of this build does not match its record ({}). The record is {recorded}. This load measured {}. \
         The 19 row hashes are: {}. If the bit change is intended, update `src/canary.rs` in a commit that notes the \
         bits moved; otherwise do not serve this build.",
        key.describe(),
        hex(&report.canary_hash),
        rows.join(" ")
    ))
}

/// Decide open from the canary result of a load.
pub fn verify(check: CanaryCheck, key: &Key, run: &Result<Report, String>) -> Result<(), Qwen4Error> {
    let report = run
        .as_ref()
        .map_err(|cause| Qwen4Error::new(format!("the canary did not finish: {cause}")))?;
    if check == CanaryCheck::Measure {
        return Ok(());
    }
    match record(key) {
        None => Err(no_record_error(key, Some(&hex(&report.canary_hash)))),
        Some(recorded) if recorded == hex(&report.canary_hash) => Ok(()),
        Some(recorded) => Err(mismatch_error(key, recorded, report)),
    }
}

/// Format a `Record` entry line ready to paste into `RECORDS`.
pub fn table_line(key: &Key, hash: &[u8; 32]) -> String {
    format!(
        "Record {{ checkpoint: \"{}\", fast_mm: {}, head8: {}, kv_f16: {}, canary_hash: \"{}\" }}",
        key.checkpoint,
        key.fast_mm,
        key.head8,
        key.kv_f16,
        hex(hash)
    )
}

static LOAD_RUNS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub(crate) fn count_load_run() {
    LOAD_RUNS.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
}

pub fn load_runs() -> u64 {
    LOAD_RUNS.load(std::sync::atomic::Ordering::SeqCst)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Which {
    Short,
    Long,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    ShortPrefill,
    LongPrefill,
    Decode,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlannedPass {
    pub phase: Phase,
    pub segments: Vec<(Which, usize)>,
}

/// Planned passes: 5 tokens of A, 256 + 44 tokens of B, then 8 joined 2-segment decode passes.
pub fn plan() -> Vec<PlannedPass> {
    let mut passes = vec![
        PlannedPass {
            phase: Phase::ShortPrefill,
            segments: vec![(Which::Short, SHORT_IDS.len())],
        },
        PlannedPass {
            phase: Phase::LongPrefill,
            segments: vec![(Which::Long, LONG_FIRST_PASS)],
        },
        PlannedPass {
            phase: Phase::LongPrefill,
            segments: vec![(Which::Long, LONG_IDS.len() - LONG_FIRST_PASS)],
        },
    ];
    for _ in 0..DECODE_STEPS {
        passes.push(PlannedPass {
            phase: Phase::Decode,
            segments: vec![(Which::Short, 1), (Which::Long, 1)],
        });
    }
    passes
}

impl Which {
    pub fn tokens_needed(self) -> usize {
        let prompt = match self {
            Which::Short => SHORT_IDS.len(),
            Which::Long => LONG_IDS.len(),
        };
        prompt + DECODE_STEPS
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PassCall {
    pub phase: Phase,
    pub contexts: Vec<Which>,
    pub lens: Vec<u32>,
    pub tokens: Vec<i32>,
}

#[derive(Clone, Debug)]
pub struct Report {
    pub row_hashes: Vec<[u8; 32]>,
    pub canary_hash: [u8; 32],
    pub sampled_short: Vec<i32>,
    pub sampled_long: Vec<i32>,
    pub short_ms: f64,
    pub long_ms: f64,
    pub decode_ms: f64,
    pub total_ms: f64,
}

/// Lowest-index argmax; refuses any non-finite value.
pub fn argmax(row: usize, values: &[f32]) -> Result<i32, String> {
    let mut best: Option<(usize, f32)> = None;
    for (index, &value) in values.iter().enumerate() {
        if !value.is_finite() {
            return Err(format!(
                "row {row} of the canary has {value} at index {index}, which is not finite; \
                 free the engine and restart the process"
            ));
        }
        match best {
            Some((_, top)) if value <= top => {}
            _ => best = Some((index, value)),
        }
    }
    match best {
        Some((index, _)) => i32::try_from(index).map_err(|_| format!("row {row} of the canary is too long")),
        None => Err(format!("row {row} of the canary is empty; the engine gave no logits")),
    }
}

/// SHA-256 of raw little-endian f32 bytes (`-0.0` and `+0.0` differ).
pub fn row_hash(values: &[f32]) -> [u8; 32] {
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for value in values {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    Sha256::digest(&bytes).into()
}

/// SHA-256 over TAG, short ids, long ids, and row hashes.
pub fn canary_hash(short: &[i32], long: &[i32], rows: &[[u8; 32]]) -> [u8; 32] {
    let mut sha = Sha256::new();
    sha.update(TAG);
    for ids in [short, long] {
        sha.update((ids.len() as u32).to_le_bytes());
        for id in ids {
            sha.update(id.to_le_bytes());
        }
    }
    sha.update((rows.len() as u32).to_le_bytes());
    for row in rows {
        sha.update(row);
    }
    sha.finalize().into()
}

pub fn hex(hash: &[u8; 32]) -> String {
    hash.iter().map(|byte| format!("{byte:02x}")).collect()
}

/// Run the canary using `pass` closure (returns one `VOCAB` f32 row per segment).
pub fn run(mut pass: impl FnMut(&PassCall) -> Result<Vec<Vec<f32>>, String>) -> Result<Report, String> {
    let started = Instant::now();
    let mut fed = [0usize; 2];
    let mut last: [Option<i32>; 2] = [None, None];
    let mut sampled: [Vec<i32>; 2] = [Vec::new(), Vec::new()];
    let mut row_hashes = Vec::with_capacity(ROWS);
    let mut ms = [0f64; 3];
    for planned in plan() {
        let mut call = PassCall {
            phase: planned.phase,
            contexts: Vec::new(),
            lens: Vec::new(),
            tokens: Vec::new(),
        };
        for &(which, count) in &planned.segments {
            let slot = which as usize;
            let ids: &[i32] = if which == Which::Short { &SHORT_IDS } else { &LONG_IDS };
            call.contexts.push(which);
            call.lens.push(count as u32);
            if planned.phase == Phase::Decode {
                let token = last[slot].ok_or_else(|| "a decode step has no token before its prefill".to_owned())?;
                call.tokens.push(token);
            } else {
                call.tokens.extend_from_slice(&ids[fed[slot]..fed[slot] + count]);
                fed[slot] += count;
            }
        }
        let timer = Instant::now();
        let rows = pass(&call)?;
        ms[planned.phase as usize] += timer.elapsed().as_secs_f64() * 1000.0;
        if rows.len() != call.contexts.len() {
            return Err(format!(
                "a canary pass of {} segments gave {} logits rows; the engine must give one row for each segment",
                call.contexts.len(),
                rows.len()
            ));
        }
        for (which, row) in call.contexts.iter().zip(&rows) {
            if row.len() != spec::VOCAB as usize {
                return Err(format!(
                    "row {} of the canary has {} values, but the vocabulary has {}",
                    row_hashes.len(),
                    row.len(),
                    spec::VOCAB
                ));
            }
            let token = argmax(row_hashes.len(), row)?;
            row_hashes.push(row_hash(row));
            last[*which as usize] = Some(token);
            sampled[*which as usize].push(token);
        }
    }
    if row_hashes.len() != ROWS {
        return Err(format!(
            "the canary made {} rows, but the plan has {ROWS}",
            row_hashes.len()
        ));
    }
    let [sampled_short, sampled_long] = sampled;
    Ok(Report {
        canary_hash: canary_hash(&SHORT_IDS, &LONG_IDS, &row_hashes),
        row_hashes,
        sampled_short,
        sampled_long,
        short_ms: ms[Phase::ShortPrefill as usize],
        long_ms: ms[Phase::LongPrefill as usize],
        decode_ms: ms[Phase::Decode as usize],
        total_ms: started.elapsed().as_secs_f64() * 1000.0,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn peak(at: usize) -> Vec<f32> {
        let mut row = vec![0.0f32; spec::VOCAB as usize];
        row[at] = 1.0;
        row
    }

    #[test]
    fn ids_match_qwen4_oracle_fixture_and_fit_vocab() {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../nagaya-family-qwen4/tests/fixtures/oracle.json"
        );
        let fixture: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
        let ids = |name: &str| -> Vec<i32> {
            let prompt = fixture["prompts"]
                .as_array()
                .unwrap()
                .iter()
                .find(|p| p["name"] == name)
                .unwrap_or_else(|| panic!("fixture missing prompt {name}"));
            prompt["ids"]
                .as_array()
                .unwrap()
                .iter()
                .map(|id| id.as_i64().unwrap() as i32)
                .collect()
        };
        assert_eq!(SHORT_IDS.to_vec(), ids("plain"));
        assert_eq!(LONG_IDS.to_vec(), ids("longer")[..300].to_vec());
        assert!(
            SHORT_IDS
                .iter()
                .chain(&LONG_IDS)
                .all(|id| (0..spec::VOCAB as i32).contains(id))
        );
        assert_eq!(fixture["vocab"].as_u64(), Some(u64::from(spec::VOCAB)));
    }

    #[test]
    fn negative_zero_and_zero_have_distinct_hashes() {
        assert_ne!(row_hash(&[-0.0]), row_hash(&[0.0]));
    }

    #[test]
    fn argmax_tie_is_lowest_index_and_rejects_non_finite() {
        assert_eq!(argmax(0, &[1.0, 3.0, 3.0, 2.0]), Ok(1));
        assert!(argmax(2, &[1.0, f32::NAN]).is_err());
        assert!(argmax(2, &[f32::INFINITY]).is_err());
        assert!(argmax(0, &[]).is_err());
    }

    #[test]
    fn plan_and_driver_feed_per_context_argmax() {
        let mut calls = Vec::new();
        let report = run(|call| {
            let k = calls.len();
            calls.push(call.clone());
            Ok(call
                .contexts
                .iter()
                .map(|w| peak(if *w == Which::Short { 100 + k } else { 200 + k }))
                .collect())
        })
        .unwrap();
        assert_eq!(calls.len(), 3 + DECODE_STEPS);
        assert_eq!(calls[0].tokens, SHORT_IDS.to_vec());
        assert_eq!(calls[1].tokens, LONG_IDS[..256].to_vec());
        assert_eq!(calls[2].tokens, LONG_IDS[256..].to_vec());
        assert_eq!(calls[3].tokens, vec![100, 202]);
        assert_eq!(report.row_hashes.len(), ROWS);
        assert_eq!(
            report.canary_hash,
            canary_hash(&SHORT_IDS, &LONG_IDS, &report.row_hashes)
        );
    }

    #[test]
    fn verify_and_table_line_behave_as_specified() {
        let recorded_fast = Key {
            checkpoint: "spot-sha256:c585fe85eb9b58de4e39459992cc798854afccfcba6ebd03348d7596df457b85".to_owned(),
            fast_mm: true,
            head8: false,
            kv_f16: false,
        };
        let recorded_exact = Key {
            checkpoint: recorded_fast.checkpoint.clone(),
            fast_mm: false,
            head8: false,
            kv_f16: false,
        };
        // The BF16 head records do not stand for the int8 head: its bits differ.
        let head8 = Key {
            head8: true,
            ..recorded_fast.clone()
        };
        assert_ne!(record(&head8), record(&recorded_fast));
        assert_eq!(
            record(&head8),
            Some("f0c9bc9adbea4a222b3fd4005aa2fb973c48070b91fbbf6bb9f9b1baed4a8f61")
        );
        assert!(head8.describe().ends_with("QWEN4_HEAD8=1, QWEN4_KV_F16=0"));
        // The f32 cache records do not stand for the f16 cache: its bits differ.
        for base in [&recorded_fast, &head8] {
            let kv_f16 = Key {
                kv_f16: true,
                ..base.clone()
            };
            assert_ne!(record(&kv_f16), record(base));
            assert!(kv_f16.describe().ends_with("QWEN4_KV_F16=1"));
        }
        let kv_f16 = Key {
            kv_f16: true,
            ..recorded_fast.clone()
        };
        assert_eq!(
            record(&kv_f16),
            Some("162e1d86b52d4259d32a7d7ba090b63b0f472b7b94f51e97a61ab8ad8da5f504")
        );
        assert_eq!(
            record(&recorded_fast),
            Some("6d91830c138c55ed236d26683d0879d9f8eee711e71596867602a1cae3bc3055")
        );
        assert_eq!(
            record(&recorded_exact),
            Some("89512c1c9720c493ff041ab00525a9c761dfbe14a843690e4549dd16f12c1c8a")
        );
        assert_eq!(
            identity_hash(CanaryCheck::Record, &recorded_fast).unwrap(),
            "6d91830c138c55ed236d26683d0879d9f8eee711e71596867602a1cae3bc3055"
        );
        let key = Key {
            checkpoint: "spot-sha256:abc".to_owned(),
            fast_mm: true,
            head8: false,
            kv_f16: false,
        };
        let line = table_line(&key, &[0xab; 32]);
        assert_eq!(
            line,
            format!(
                "Record {{ checkpoint: \"spot-sha256:abc\", fast_mm: true, head8: false, kv_f16: false, canary_hash: \"{}\" }}",
                "ab".repeat(32)
            )
        );
        let report = Report {
            row_hashes: (0..ROWS).map(|i| [i as u8; 32]).collect(),
            canary_hash: [7; 32],
            sampled_short: Vec::new(),
            sampled_long: Vec::new(),
            short_ms: 0.0,
            long_ms: 0.0,
            decode_ms: 0.0,
            total_ms: 0.0,
        };
        assert_eq!(verify(CanaryCheck::Measure, &key, &Ok(report.clone())), Ok(()));
        let err = verify(CanaryCheck::Record, &key, &Ok(report.clone())).unwrap_err();
        assert_eq!(err.kind(), crate::worker::Qwen4ErrorKind::Canary);
        assert!(err.message().contains(&hex(&[7; 32])));
        // Mismatch against recorded hash fails with Canary kind and names both hashes.
        let mismatch = verify(CanaryCheck::Record, &recorded_fast, &Ok(report)).unwrap_err();
        assert_eq!(mismatch.kind(), crate::worker::Qwen4ErrorKind::Canary);
        assert!(mismatch.message().contains("does not match its record"));
    }
}
