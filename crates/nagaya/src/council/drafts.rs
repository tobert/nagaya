//! The choice of `K` for a block of drafts, and the calibration of the drafter's confidences (engine-abi "Drafts";
//! milestone 37, stage d of the DFlash2 drafter on the GB10 Inkling 2 engine).
//!
//! Decided 2026-11-30: the `K` of each block (0 to `max_k`) is cut by a per-depth calibrated confidence. The rule is
//! the simulation's, `Truncate.keep` and `Calibration` of `tools/inkling2_dflash2_run.py`, ported as is so that the
//! simulation is the oracle of this code: `tests/fixtures/drafts_truncate.json`, written by `tools/drafts_fixture.py`,
//! holds its bins and its `K` on a fixed input.
//!
//! What the simulation does not have, all **Proposed** in the design: a prior of frozen counts at a weight of at most
//! [`PRIOR_WEIGHT`] a bin, the halving of a bin's counts above [`HALVE_AT`], and a running rate per class (greedy and
//! sampled), an exponential average of tokens per step over blocks.
//!
//! Pure logic: no engine and no I/O. The generation job holds one [`DraftStats`] per served model.

use nagaya_abi::{DraftLimits, DraftOut};
use nagaya_council::sampler::Settings;

/// The depths that the calibration keeps: the most drafts of a block.
pub const DEPTHS: usize = 7;

/// The edges of the bins of confidence. The last bin holds 0.9 to 1.0 with 1.0 in it.
pub const EDGES: [f64; 7] = [0.0, 0.2, 0.4, 0.6, 0.8, 0.9, 1.0];

const BINS: usize = EDGES.len() - 1;

/// The most weight of a prior bin: a bin of the prior with more counts is scaled down to this many, its hit rate kept.
/// The estimate `(hits + 0.5) / (n + 1)` of a scaled bin then reads a little nearer 0.5 than the raw counts would (1.4
/// points at most, on the confident bins), a conservative start. The online counts move it within a few hundred blocks.
pub const PRIOR_WEIGHT: f64 = 32.0;

/// When a bin's count passes this, both of its counts halve, so that recent outcomes weigh more.
pub const HALVE_AT: f64 = 1024.0;

/// The weight of one block in the running rate.
pub const RATE_WEIGHT: f64 = 1.0 / 32.0;

/// The counts `(n, hits)` per depth and bin of the calibration of the D1b texts: the drafter's output at every anchor of
/// the 9 texts of stage (a), 3,972 anchors (`docs/gb10-research.md` D1b on branch `gb10-dflash2`). Printed by
/// `tools/drafts_fixture.py --prior` from the outputs of `inkling2_dflash2_run.py draft`.
const D1B_PRIOR: [[(u32, u32); BINS]; DEPTHS] = [
    [(40, 4), (407, 141), (610, 313), (630, 422), (326, 246), (1959, 1892)],
    [(20, 1), (298, 93), (442, 189), (425, 242), (239, 163), (1585, 1498)],
    [(15, 2), (196, 52), (306, 123), (289, 161), (174, 111), (1200, 1125)],
    [(7, 1), (124, 33), (189, 72), (217, 109), (110, 72), (922, 854)],
    [(2, 0), (64, 20), (128, 31), (132, 80), (90, 60), (722, 669)],
    [(4, 1), (48, 14), (76, 28), (107, 51), (52, 30), (571, 533)],
    [(2, 1), (23, 6), (57, 13), (74, 35), (53, 32), (447, 420)],
];

/// The class of a request, which keeps its own bins and rate: the chance that a sampled token equals a draft is below
/// the greedy chance.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Class {
    /// Temperature 0, or `top_k` 1.
    Greedy,
    /// Any other request.
    Sampled,
}

impl Class {
    /// The class of the settings of a request.
    pub fn of(settings: &Settings) -> Self {
        if settings.temperature == 0.0 || settings.top_k == 1 {
            Class::Greedy
        } else {
            Class::Sampled
        }
    }

    fn index(self) -> usize {
        match self {
            Class::Greedy => 0,
            Class::Sampled => 1,
        }
    }

    /// The rate that a class starts from: 1.6, the simulation's fixed point at a drafter cost of 0.33 steps, for
    /// greedy; 1.4 for sampled, lower because inkspren reports sampled drafts at 0.9 of its greedy speed (DFlash2
    /// design 1.4).
    fn start_rate(self) -> f64 {
        match self {
            Class::Greedy => 1.6,
            Class::Sampled => 1.4,
        }
    }
}

/// P(draft `d` is right | the drafts before it are right, its confidence in a bin), per depth, from counts.
#[derive(Clone, Debug, PartialEq)]
pub struct Calibration {
    n: [[f64; BINS]; DEPTHS],
    hits: [[f64; BINS]; DEPTHS],
}

impl Calibration {
    /// A calibration with no counts: each bin reads 0.5.
    pub fn empty() -> Self {
        Self {
            n: [[0.0; BINS]; DEPTHS],
            hits: [[0.0; BINS]; DEPTHS],
        }
    }

    /// The prior: the D1b counts, each bin scaled down to at most [`PRIOR_WEIGHT`] counts with its hit rate kept.
    pub fn prior() -> Self {
        let mut cal = Self::empty();
        for (d, bins) in D1B_PRIOR.iter().enumerate() {
            for (b, &(n, hits)) in bins.iter().enumerate() {
                let (n, hits) = (f64::from(n), f64::from(hits));
                let scale = if n > PRIOR_WEIGHT { PRIOR_WEIGHT / n } else { 1.0 };
                cal.n[d][b] = n * scale;
                cal.hits[d][b] = hits * scale;
            }
        }
        cal
    }

    /// The bin of a confidence: the first bin whose upper edge is above it, or the last bin. A NaN goes to the last
    /// bin, as in the simulation.
    pub fn bin(c: f64) -> usize {
        for (i, edge) in EDGES[1..BINS].iter().enumerate() {
            if c < *edge {
                return i;
            }
        }
        BINS - 1
    }

    /// Score one block's drafts against the reply's tokens after the anchor (`truth`, shorter than the drafts at the
    /// end of a reply). Each depth up to the first wrong draft counts once; the first wrong draft counts as a miss,
    /// and the depths after it do not count, because their condition (the drafts before are right) is false.
    pub fn add(&mut self, drafts: &[u32], conf: &[f32], truth: &[u32]) {
        for d in 0..DEPTHS.min(truth.len()).min(drafts.len()).min(conf.len()) {
            let b = Self::bin(f64::from(conf[d]));
            self.n[d][b] += 1.0;
            let right = drafts[d] == truth[d];
            if right {
                self.hits[d][b] += 1.0;
            }
            if self.n[d][b] > HALVE_AT {
                self.n[d][b] /= 2.0;
                self.hits[d][b] /= 2.0;
            }
            if !right {
                return;
            }
        }
    }

    /// The estimate of a bin: `(hits + 0.5) / (n + 1)`. A bin with no counts reads 0.5, not 0 or 1.
    pub fn p(&self, d: usize, c: f64) -> f64 {
        let b = Self::bin(c);
        (self.hits[d][b] + 0.5) / (self.n[d][b] + 1.0)
    }

    /// The counts `(n, hits)` of a bin.
    pub fn counts(&self, d: usize, b: usize) -> (f64, f64) {
        (self.n[d][b], self.hits[d][b])
    }
}

/// The `K` of a block, the simulation's `Truncate.keep`: keep draft `d + 1` while the chance that drafts 1 to `d + 1`
/// are all right is above `rate` times the steps that its row adds, `cost(d + 2) - cost(d + 1)`. `cost(rows)` is the
/// cost of a block of `rows` rows in decode steps. `K` 0 keeps no draft.
pub fn keep(cal: &Calibration, cost: impl Fn(usize) -> f64, rate: f64, conf: &[f32], max_k: usize) -> usize {
    let mut prod = 1.0;
    let mut k = 0;
    for (d, c) in conf.iter().enumerate().take(max_k.min(DEPTHS)) {
        prod *= cal.p(d, f64::from(*c));
        if prod <= rate * (cost(d + 2) - cost(d + 1)) {
            break;
        }
        k = d + 1;
    }
    k
}

/// The calibration and the rate of one class.
#[derive(Clone, Debug, PartialEq)]
pub struct ClassStats {
    pub calibration: Calibration,
    /// Tokens per decode step of the drafted run, a running average over blocks.
    pub rate: f64,
    /// The blocks that drafted, and the drafts that they checked and kept.
    pub blocks: u64,
    pub checked: u64,
    pub kept: u64,
}

/// The state of the drafts of one served model: per class, the calibration and the running rate. It is not
/// persisted; it starts from the prior.
#[derive(Clone, Debug, PartialEq)]
pub struct DraftStats {
    classes: [ClassStats; 2],
}

impl Default for DraftStats {
    fn default() -> Self {
        Self::new()
    }
}

impl DraftStats {
    /// The stats of a served model that has drafted nothing: the prior and the start rates.
    pub fn new() -> Self {
        let class = |c: Class| ClassStats {
            calibration: Calibration::prior(),
            rate: c.start_rate(),
            blocks: 0,
            checked: 0,
            kept: 0,
        };
        Self {
            classes: [class(Class::Greedy), class(Class::Sampled)],
        }
    }

    /// The stats of a class.
    pub fn class(&self, class: Class) -> &ClassStats {
        &self.classes[class.index()]
    }

    /// The `K` of a block with the confidences `conf`, before the clamps of the job.
    pub fn choose(&self, class: Class, conf: &[f32], limits: &DraftLimits) -> usize {
        let stats = self.class(class);
        keep(
            &stats.calibration,
            |rows| limits.cost(rows),
            stats.rate,
            conf,
            limits.max_k as usize,
        )
    }

    /// Count a block that checked `k` drafts and kept `kept` of them, and move the rate toward its tokens per step:
    /// `kept + 1` tokens for `cost(k + 1)` steps of the pass and the drafter's cost.
    pub fn block(&mut self, class: Class, k: usize, kept: usize, limits: &DraftLimits) {
        let stats = &mut self.classes[class.index()];
        let steps = limits.cost(k + 1) + f64::from(limits.draft_cost);
        stats.rate += ((kept + 1) as f64 / steps - stats.rate) * RATE_WEIGHT;
        stats.blocks += 1;
        stats.checked += k as u64;
        stats.kept += kept as u64;
    }

    /// Score a block's drafts against the reply's tokens after its anchor.
    pub fn score(&mut self, class: Class, drafts: &[u32], conf: &[f32], truth: &[u32]) {
        self.classes[class.index()].calibration.add(drafts, conf, truth);
    }
}

/// The blocks of one reply, for the line that the job logs at its end (the speed gates of stage f read it): the
/// blocks, the drafts that they checked and kept, and the blocks that checked no draft (`K` 0).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ReplyDrafts {
    pub blocks: u64,
    pub checked: u64,
    pub kept: u64,
    pub empty: u64,
}

impl ReplyDrafts {
    /// Count a block that checked `k` drafts and kept `kept` of them.
    pub fn add(&mut self, k: usize, kept: usize) {
        self.blocks += 1;
        self.checked += k as u64;
        self.kept += kept as u64;
        self.empty += u64::from(k == 0);
    }
}

/// The drafts of a reply's blocks that wait for the reply's tokens after their anchors. A block is scored on all its
/// drafts, also those beyond its `K`, against the reply's text, so the cut does not censor the calibration.
#[derive(Clone, Debug, Default)]
pub struct Unscored {
    /// The index in the reply of the first token after the anchor, and the drafts.
    blocks: Vec<(usize, DraftOut)>,
}

impl Unscored {
    /// Keep the drafts of a block whose first draft is for the reply's token at index `first`.
    pub fn push(&mut self, first: usize, out: DraftOut) {
        self.blocks.push((first, out));
    }

    /// Score each block whose drafts the reply covers, or every block when the reply has ended. `reply` is the
    /// reply's tokens so far.
    pub fn score(&mut self, stats: &mut DraftStats, class: Class, reply: &[u32], ended: bool) {
        self.blocks.retain(|(first, out)| {
            let end = first + out.tokens.len();
            if reply.len() < end && !ended {
                return true;
            }
            let truth = &reply[(*first).min(reply.len())..end.min(reply.len())];
            stats.score(class, &out.tokens, &out.confidence, truth);
            false
        });
    }

    /// The blocks that wait.
    pub fn len(&self) -> usize {
        self.blocks.len()
    }

    /// True when no block waits.
    pub fn is_empty(&self) -> bool {
        self.blocks.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;

    const FIXTURE: &str = include_str!("../../tests/fixtures/drafts_truncate.json");

    fn f32s(value: &Value) -> Vec<f32> {
        value
            .as_array()
            .unwrap()
            .iter()
            .map(|bits| f32::from_bits(bits.as_u64().unwrap() as u32))
            .collect()
    }

    fn u32s(value: &Value) -> Vec<u32> {
        value
            .as_array()
            .unwrap()
            .iter()
            .map(|t| t.as_u64().unwrap() as u32)
            .collect()
    }

    fn fixture() -> Value {
        serde_json::from_str(FIXTURE).unwrap()
    }

    /// The calibration of the fixture's adds.
    fn fixture_calibration(fixture: &Value) -> Calibration {
        let mut cal = Calibration::empty();
        for add in fixture["adds"].as_array().unwrap() {
            cal.add(&u32s(&add["drafts"]), &f32s(&add["conf"]), &u32s(&add["truth"]));
        }
        cal
    }

    #[test]
    fn the_bins_after_the_fixtures_adds_equal_the_simulations() {
        let fixture = fixture();
        let edges: Vec<f64> = fixture["edges"]
            .as_array()
            .unwrap()
            .iter()
            .map(|e| e.as_f64().unwrap())
            .collect();
        assert_eq!(edges, EDGES);
        let cal = fixture_calibration(&fixture);
        for d in 0..DEPTHS {
            for b in 0..BINS {
                let n = fixture["n"][d][b].as_u64().unwrap() as f64;
                let hits = fixture["hits"][d][b].as_u64().unwrap() as f64;
                assert_eq!(cal.counts(d, b), (n, hits), "depth {d}, bin {b}");
            }
        }
    }

    #[test]
    fn the_k_of_each_case_equals_the_simulations() {
        let fixture = fixture();
        let cal = fixture_calibration(&fixture);
        let cost: Vec<f64> = fixture["cost"]
            .as_array()
            .unwrap()
            .iter()
            .map(|bits| f64::from_bits(bits.as_u64().unwrap()))
            .collect();
        let cases = fixture["cases"].as_array().unwrap();
        assert!(cases.len() >= 100, "the fixture has its cases");
        let mut seen = [0usize; DEPTHS + 1];
        for (i, case) in cases.iter().enumerate() {
            let rate = f64::from_bits(case["rate"].as_u64().unwrap());
            let k = keep(&cal, |rows| cost[rows - 1], rate, &f32s(&case["conf"]), DEPTHS);
            assert_eq!(k as u64, case["k"].as_u64().unwrap(), "case {i}");
            seen[k] += 1;
        }
        // The cases reach a cut at no draft, inside the block and at the whole block.
        assert!(seen[0] > 0 && seen[3] > 0 && seen[DEPTHS] > 0, "{seen:?}");
    }

    #[test]
    fn the_d1b_costs_of_the_fixture_are_the_tables_rows() {
        // The D1b table of the design, 6 and 7 rows interpolated on the line from 5 to 8 rows.
        let fixture = fixture();
        let cost: Vec<f64> = fixture["cost"]
            .as_array()
            .unwrap()
            .iter()
            .map(|bits| f64::from_bits(bits.as_u64().unwrap()))
            .collect();
        assert_eq!(cost.len(), DEPTHS + 1);
        assert_eq!((cost[0], cost[1], cost[4], cost[7]), (1.0, 1.17, 1.51, 1.77));
        assert!((cost[5] - (1.51 + 0.26 / 3.0)).abs() < 1e-12);
    }

    #[test]
    fn the_prior_keeps_each_bins_rate_at_a_weight_of_at_most_32() {
        let cal = Calibration::prior();
        let (n, hits) = cal.counts(0, 5);
        assert_eq!(n, PRIOR_WEIGHT);
        assert!((hits / n - 1892.0 / 1959.0).abs() < 1e-12);
        // A bin with fewer counts keeps them.
        assert_eq!(cal.counts(4, 0), (2.0, 0.0));
        // The prior cuts a block of confident drafts long and a block of doubtful ones short.
        let limits = DraftLimits {
            max_k: 7,
            cycles: Vec::new(),
            block_cost: vec![1.0, 1.17, 1.29, 1.40, 1.51, 1.597, 1.683, 1.77],
            draft_cost: 0.3,
            rows_exact: true,
        };
        let stats = DraftStats::new();
        assert_eq!(stats.choose(Class::Greedy, &[0.99; 7], &limits), 7);
        assert_eq!(stats.choose(Class::Greedy, &[0.05; 7], &limits), 0);
    }

    #[test]
    fn a_bin_halves_its_counts_above_1024() {
        let mut cal = Calibration::empty();
        for i in 0..1025 {
            // Every third draft is wrong.
            let truth = if i % 3 == 0 { 1 } else { 0 };
            cal.add(&[0], &[0.95], &[truth]);
        }
        let (n, hits) = cal.counts(0, 5);
        assert_eq!(n, 1025.0 / 2.0);
        assert_eq!(hits, 683.0 / 2.0);
    }

    #[test]
    fn scoring_stops_at_the_first_wrong_draft_and_reaches_beyond_the_cut() {
        let mut stats = DraftStats::new();
        let before = stats.class(Class::Greedy).calibration.clone();
        let mut unscored = Unscored::default();
        // A block that drafted 7 tokens after the reply's token at index 0; its K was 1, say.
        unscored.push(
            1,
            DraftOut {
                tokens: vec![10, 11, 12, 13, 14, 15, 16],
                confidence: vec![0.95; 7],
            },
        );
        unscored.score(&mut stats, Class::Greedy, &[9, 10, 11, 12], false);
        assert_eq!(unscored.len(), 1, "the reply does not cover the drafts yet");
        unscored.score(&mut stats, Class::Greedy, &[9, 10, 11, 12, 13, 14, 99, 16], false);
        assert!(unscored.is_empty());
        let after = &stats.class(Class::Greedy).calibration;
        for d in 0..DEPTHS {
            let (n0, h0) = before.counts(d, 5);
            let (n1, h1) = after.counts(d, 5);
            match d {
                0..=4 => assert_eq!((n1 - n0, h1 - h0), (1.0, 1.0), "depth {d} is right"),
                5 => assert_eq!((n1 - n0, h1 - h0), (1.0, 0.0), "depth 6 is the first wrong draft"),
                _ => assert_eq!((n1, h1), (n0, h0), "depth 7 does not count after a wrong draft"),
            }
        }
        // At the end of a reply, a block is scored on the tokens that the reply has.
        unscored.push(
            2,
            DraftOut {
                tokens: vec![1; 7],
                confidence: vec![0.1; 7],
            },
        );
        let before = stats.class(Class::Greedy).calibration.clone();
        unscored.score(&mut stats, Class::Greedy, &[0, 0, 1, 1], true);
        assert!(unscored.is_empty());
        let after = &stats.class(Class::Greedy).calibration;
        assert_eq!(after.counts(1, 0).0 - before.counts(1, 0).0, 1.0);
        assert_eq!(after.counts(2, 0), before.counts(2, 0));
    }

    #[test]
    fn the_rate_moves_toward_the_tokens_per_step_of_each_block() {
        let limits = DraftLimits {
            max_k: 7,
            cycles: Vec::new(),
            block_cost: vec![1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 2.75],
            draft_cost: 0.25,
            rows_exact: true,
        };
        let mut stats = DraftStats::new();
        // 4 tokens for 1.75 + 0.25 steps: 2 tokens a step.
        stats.block(Class::Sampled, 3, 3, &limits);
        let rate = stats.class(Class::Sampled).rate;
        assert!((rate - (1.4 + (2.0 - 1.4) / 32.0)).abs() < 1e-12, "{rate}");
        assert_eq!(stats.class(Class::Greedy).rate, 1.6, "the classes keep their own rates");
        let s = stats.class(Class::Sampled);
        assert_eq!((s.blocks, s.checked, s.kept), (1, 3, 3));
    }

    #[test]
    fn a_replys_counts_keep_its_blocks_and_the_blocks_that_checked_no_draft() {
        let mut reply = ReplyDrafts::default();
        // A block of K 0, a block whose first draft was refused, one that kept 2 of 3, and one that kept all 7.
        for (k, kept) in [(0, 0), (2, 0), (3, 2), (7, 7)] {
            reply.add(k, kept);
        }
        assert_eq!(
            reply,
            ReplyDrafts {
                blocks: 4,
                checked: 12,
                kept: 9,
                empty: 1
            }
        );
    }
}
