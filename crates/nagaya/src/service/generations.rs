//! Generations (nagaya-api "Generations"): a reply sampled after a context, with the sampler of spec 11.2.

use std::collections::{BTreeMap, VecDeque};
use std::hash::{BuildHasher, Hasher};
use std::sync::mpsc::{Sender, SyncSender};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use nagaya_abi::{DraftError, DraftLimits, DraftOut, Kind};
use nagaya_api::Invalid;
use nagaya_api::context::{Context, Usage};
use nagaya_api::generation::{
    Finish, GenerationDone, GenerationRequest, Phase, ReplyStats, ReplyToolCall, TokenEvent, TokenStats,
};
use nagaya_api::message::Message;
use nagaya_model::build::{BoundaryRecipe, decoded_recipe, range_recipe, recipes_with_cuts};
use nagaya_model::family::{Boundary, Family, FamilyError, ParsedReply, Rendering, ReplyCall, ReplyParser, ReplyStart};
use nagaya_model::latent::{LatentMap, top};
use nagaya_model::sampler::{Settings, pick_except, survivors_except, token_stats};
use nagaya_model::soft::{self, Mix, SoftMap, SoftPlan, Span};
use nagaya_model::trace::Trace;
use nagaya_store::{ContentId, Reason, RecipeId};

use super::MediaRead;
use super::build::{ContextBody, Cut, Extension, Finished, Got, JobControl, Shared, Then, Want};
use super::drafts::{Class, DraftStats, ReplyDrafts, Unscored};
use super::error::ServiceError;
use super::records::{HeadNote, SealNote};
use super::{Schedule, Service, snapshot_id};

/// The most tokens that a generation feeds after its reply to hold the head (nagaya-api "Generations": "at most a few
/// tokens of feeding").
pub const HEAD_FEED: usize = 8;

/// The stats of one part of a reply, from the untempered probability and the entropy of each token.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct PartStats {
    tokens: u64,
    logprob_sum: f64,
    logprob_min: f64,
    entropy_sum: f64,
    entropy_max: f64,
}

impl PartStats {
    pub(super) fn push(&mut self, p: f64, h: f64) {
        let logprob = p.ln();
        if self.tokens == 0 {
            self.logprob_min = logprob;
            self.entropy_max = h;
        }
        self.tokens += 1;
        self.logprob_sum += logprob;
        self.logprob_min = self.logprob_min.min(logprob);
        self.entropy_sum += h;
        self.entropy_max = self.entropy_max.max(h);
    }

    /// The stats in nagaya-api's shape. A part with no token has none.
    pub(super) fn finish(&self) -> Option<TokenStats> {
        (self.tokens > 0).then(|| TokenStats {
            tokens: self.tokens,
            mean_logprob: self.logprob_sum / self.tokens as f64,
            min_logprob: self.logprob_min,
            mean_entropy: self.entropy_sum / self.tokens as f64,
            max_entropy: self.entropy_max,
        })
    }
}

/// The trace of a generation (`docs/lab.md`, "`trace`"): its records, and the taps of the step that the job fed last.
pub(crate) struct Tracing {
    trace: Trace,
    /// The residual tap of the last logit row, until the sample of that row records it.
    residual: Option<Vec<f32>>,
    /// The tap `lens` of the last logit row, when the trace has a lens.
    lens: Option<Vec<f32>>,
}

impl Tracing {
    pub fn new(trace: Trace) -> Self {
        Self {
            trace,
            residual: None,
            lens: None,
        }
    }
}

fn f32s(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect()
}

/// The latent steps of a generation (docs/lab.md, "Latent steps in a request").
#[derive(Clone, Debug)]
pub(crate) struct Latent {
    /// The steps after the last token of the prompt, 1 to [`nagaya_model::latent::MAX_STEPS`].
    pub steps: usize,
    /// True when the generation keeps the top token of the logit row of each step.
    pub read: bool,
    /// True when the steps end at the first step whose top token ends the reasoning or the turn.
    pub stop: bool,
    /// The map from the residual tap to the next input row.
    pub map: Arc<LatentMap>,
}

/// The latent steps of a generation while they run.
struct LatentRun {
    plan: Latent,
    /// The latent rows that the slot holds.
    fed: usize,
    /// The top token of the logit row of each step, when the plan reads them.
    read: Vec<u32>,
}

/// The soft inputs of a generation (docs/lab.md, "Soft inputs in a request"): the plan and the embedding table.
#[derive(Clone)]
pub(crate) struct Soft {
    pub plan: SoftPlan,
    /// The width of a row of the table.
    pub width: usize,
    /// The row of the embedding table for a token id, as `f32`.
    pub table: Arc<dyn Fn(u32) -> Vec<f32> + Send + Sync>,
}

/// The soft inputs of a generation while it samples.
struct SoftRun {
    soft: Soft,
    /// The tokens of the span, and the tokens of the span that fed a soft row.
    steps: usize,
    mixed: usize,
    /// The sum of the share of each step of the span.
    share: f64,
}

/// The drafts of a generation (engine-abi "Drafts"; DFlash2 design 1.1). Each block drafts after the last sampled
/// token, checks the first `K` drafts in one verify pass, draws each row with the plain draw, keeps a draft only when it
/// equals the token drawn before it, and rewinds the slot past the rows of the refused drafts. The tokens equal those
/// of a reply with no drafts.
pub(crate) struct Drafting {
    /// The calibration and the rate of the served model, which its jobs share.
    stats: Arc<Mutex<DraftStats>>,
    limits: DraftLimits,
    class: Class,
    /// The most rows of a verify pass: the engine's logit rows and pass inputs, and the chunk of the job.
    max_rows: usize,
    /// The drafts that wait for the reply's tokens after their anchors.
    unscored: Unscored,
    /// The block that runs.
    block: Option<Block>,
    /// The blocks of this reply, for the line logged at its end.
    reply: ReplyDrafts,
}

impl Drafting {
    pub(crate) fn new(stats: Arc<Mutex<DraftStats>>, limits: DraftLimits, class: Class, max_rows: usize) -> Self {
        Self {
            stats,
            limits,
            class,
            max_rows,
            unscored: Unscored::default(),
            block: None,
            reply: ReplyDrafts::default(),
        }
    }
}

/// A block of drafts that runs.
struct Block {
    /// The tokens of the slot before the block. The anchor is at this position.
    n: usize,
    /// The drafts that the verify pass checks.
    drafts: Vec<u32>,
    /// What the reply does after the truncate of the block.
    then: Option<AfterBlock>,
}

/// What a reply does after a block, once the slot holds only kept tokens.
enum AfterBlock {
    /// Draft after this token, the last one drawn.
    Draft(u32),
    /// The reply ended at a token of the block.
    Finish(Option<Finish>, ParsedReply),
    /// The client went away at a token of the block.
    Cancel,
}

/// What the reply did with a drawn token.
enum Taken {
    /// It goes on.
    Next,
    /// It ended at the token, for the reason `cut` (spec 11.2).
    Ended(Option<Finish>, ParsedReply),
    /// The client went away (nagaya-api "Streams").
    Cancel,
}

/// Where a generation is.
enum Stage {
    /// The build is running.
    Building,
    /// The feed of the prompt with the residual tap, then the latent steps.
    Latent,
    /// The feed of the generation prompt and of each sampled token.
    Sampling,
    /// The feed of the tokens after the reply, then the snapshot of the head. `alone` are the tokens that a decoded
    /// head still feeds, each in a pass alone (spec 6.14).
    Head {
        recipe: RecipeId,
        boundary: Boundary,
        alone: VecDeque<u32>,
    },
    /// The reply and the head are complete.
    Done,
}

/// How a generation holds the head after its reply.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Heads {
    /// No head: a latent row is not a token, so no recipe names the state (`docs/lab.md`, "No head").
    None,
    /// A sealed head under the recipe of its boundary (spec 11.3c): the engine has no feed rule.
    Boundary,
    /// A decoded head under its own recipe (spec 6.14): the engine has a feed rule.
    Decoded,
}

/// What a generation gives back.
pub(crate) struct Reply {
    /// The sampled tokens.
    pub tokens: Vec<u32>,
    /// The tokens of the reasoning part.
    pub reasoning: u64,
    pub finish: Finish,
    pub parsed: ParsedReply,
    pub reasoning_stats: Option<TokenStats>,
    pub content_stats: Option<TokenStats>,
    /// The head after the reply, when the job held it.
    pub head: Option<(Boundary, ContentId)>,
    /// The phase of the next token, for a reply that ended with `max_tokens`.
    pub phase: Option<Phase>,
}

/// The work of a generation after its build: feed the generation prompt, sample each token, and hold the head
/// after the reply when it costs at most [`HEAD_FEED`] tokens.
pub(crate) struct GenerateThen {
    family: Arc<dyn Family>,
    context: Context,
    /// The open message of the context, for a continuation (nagaya-api "Continuations").
    open: Option<Message>,
    root: RecipeId,
    /// The seals of the state after the build: the boundaries of the build, and the cut and the seals of its chain
    /// when the build started from one.
    recipes: Vec<BoundaryRecipe>,
    /// The tokens of the prompt: the context, then the generation prompt or the open text.
    prompt: Vec<u32>,
    /// The tokens that the build makes. The generation feeds the rest of the prompt for its first logit row.
    end: usize,
    settings: Settings,
    max_tokens: usize,
    context_tokens: usize,
    /// The most tokens that the slot of the job holds.
    room: usize,
    parser: Option<Box<dyn ReplyParser>>,
    events: Option<SyncSender<TokenEvent>>,
    started: Instant,
    stage: Stage,
    sampled: Vec<u32>,
    reasoning: u64,
    stats: [PartStats; 2],
    finish: Option<Finish>,
    parsed: Option<ParsedReply>,
    head: Option<(Boundary, ContentId)>,
    /// How the generation holds its head.
    heads: Heads,
    /// True when a decode row of the reply shared its pass with the row of another job. Then the reply holds no
    /// decoded head (spec 6.14, "No head from a shared pass").
    shared: bool,
    /// The decoded heads that the build can start from: the recipe of each, and the tokens of its prompt.
    decoded: BTreeMap<RecipeId, usize>,
    /// The note of the decoded head, for the record of the reply (spec 6.17).
    note: Option<HeadNote>,
    /// The phase of the next token after the last sampled token.
    next_phase: Option<Phase>,
    /// The trace, when the request asks for one. It reads each logit row and its taps, and it changes no want but
    /// the taps of a feed.
    tracing: Option<Tracing>,
    /// The tokens that the reply never picks: the markers of the speech modes of a family that speaks (spec 11.11).
    dropped: Vec<u32>,
    /// The latent steps before the first token of the reply, when the request asks for them.
    latent: Option<LatentRun>,
    /// The soft inputs of the reply, when the request asks for them.
    soft: Option<SoftRun>,
    /// The tokens of the reply when the request forces a text, in place of the samples.
    forced: Option<Vec<u32>>,
    /// The draw that a row thread made from the next logit row, with its position (spec 3.2, "The row threads").
    drawn: Option<(usize, Result<Drawn, ServiceError>)>,
    /// The drafts of the reply, when it drafts.
    drafting: Option<Drafting>,
    /// True when a verify pass of the reply checked a draft on an engine whose drafts do not declare `rows_exact`.
    /// Then the reply holds no decoded head (spec 6.14, "No head from a draft"). With `rows_exact` each kept row has
    /// the bits of its decode step, so the reply keeps its head (spec 6.14, "The exception for drafts").
    drafted: bool,
}

/// The draw of one logit row: the token with its statistics, and the mix of a soft input.
type Drawn = (nagaya_model::sampler::Pick, Option<Mix>);

impl GenerateThen {
    /// Give each token of the span a soft input (docs/lab.md, "Soft inputs in a request"). A soft row is not a token,
    /// so a reply that fed one holds no head. A reply that fed none holds its head as a plain reply does.
    pub(crate) fn soften(&mut self, soft: Soft) {
        self.soft = Some(SoftRun {
            soft,
            steps: 0,
            mixed: 0,
            share: 0.0,
        });
    }

    /// The count of soft rows and the mean share of the steps of the span, when the request asked for soft inputs.
    pub(crate) fn soft_stats(&self) -> Option<(usize, f64)> {
        self.soft.as_ref().map(|run| {
            let mean = if run.steps == 0 {
                0.0
            } else {
                run.share / run.steps as f64
            };
            (run.mixed, mean)
        })
    }

    /// The latent rows that the slot holds before the reply. A stop can end the steps before the count of the plan.
    fn latent_steps(&self) -> usize {
        self.latent.as_ref().map_or(0, |run| run.fed)
    }

    /// The steps that ran, when the plan has a stop.
    pub(crate) fn latent_ran(&self) -> Option<usize> {
        self.latent.as_ref().filter(|run| run.plan.stop).map(|run| run.fed)
    }

    /// True when `token`, as the first token of the reply, ends the reply or leaves the reasoning. The family's reply
    /// parser decides (docs/lab.md, "The end of a step").
    fn ends_steps(&self, token: u32) -> Result<bool, ServiceError> {
        let mut probe = self
            .family
            .reply_parser(ReplyStart::of(&self.context), &self.context.tools)?;
        let reasoning = probe.phase() == Phase::Reasoning;
        // A token that the parser refuses at the start of a reply ends nothing: the reply would not start with it.
        if probe.push(token).is_err() {
            return Ok(false);
        }
        Ok(probe.ended() || (reasoning && probe.phase() != Phase::Reasoning))
    }

    /// Take the given tokens as the reply, in place of the samples (docs/lab.md, "The score of a text").
    pub(crate) fn force(&mut self, tokens: Vec<u32>) {
        self.forced = Some(tokens);
    }

    /// One latent step after a tapped pass: read its logit row, then feed the next row (docs/lab.md, "Latent steps in a
    /// request"). The pass of the prompt gives no read, because the reply's first token comes after the last step.
    fn latent_step(&mut self, row: &[f32], residual: &[u8]) -> Result<Want, ServiceError> {
        let position = self.prompt.len();
        let run = self
            .latent
            .as_mut()
            .expect("a generation in its latent stage has latent steps");
        if run.fed > 0 {
            let token = top(row).ok_or_else(|| ServiceError::internal("a latent step gave an empty logit row"))?;
            if run.plan.read {
                run.read.push(token);
            }
            if run.plan.stop && self.ends_steps(token)? {
                // The reply starts from the row of this step.
                self.stage = Stage::Sampling;
                return self.sample(row);
            }
        }
        let run = self
            .latent
            .as_mut()
            .expect("a generation in its latent stage has latent steps");
        let next = run
            .plan
            .map
            .row(residual)
            .map_err(|error| ServiceError::internal(format!("latent step {}: {error}", run.fed + 1)))?;
        let position = position + run.fed;
        run.fed += 1;
        let tap = run.fed < run.plan.steps;
        let (token, meta) = self
            .family
            .latent_record(position, 1, run.plan.map.width)
            .ok_or_else(|| ServiceError::internal("the family lost its latent rows after the request check"))?;
        Ok(Want::Latent {
            token,
            meta,
            row: next,
            position,
            tap,
            fold: run.plan.map.fold,
            kind: Kind::Decode,
        })
    }

    /// Take the logit row of the last latent step: read it, and start the reply. A generation in another stage keeps
    /// its row as it is. The ensemble calls it before it combines the row.
    pub(crate) fn end_latent(&mut self, row: &[f32]) -> Result<(), ServiceError> {
        if !matches!(self.stage, Stage::Latent) {
            return Ok(());
        }
        let run = self
            .latent
            .as_mut()
            .expect("a generation in its latent stage has latent steps");
        if run.fed != run.plan.steps {
            return Err(ServiceError::internal(format!(
                "a latent stage ended after {} of {} steps",
                run.fed, run.plan.steps
            )));
        }
        if run.plan.read {
            run.read
                .push(top(row).ok_or_else(|| ServiceError::internal("a latent step gave an empty logit row"))?);
        }
        self.stage = Stage::Sampling;
        Ok(())
    }

    /// The top token of each latent step, when the request read them.
    pub(crate) fn latent_read(&self) -> Option<&[u32]> {
        self.latent
            .as_ref()
            .filter(|run| run.plan.read)
            .map(|run| run.read.as_slice())
    }

    /// The note of the decoded head that the job held, for the record of the reply (spec 6.17).
    pub(crate) fn head_note(&self) -> Option<HeadNote> {
        self.note.clone().filter(|_| self.head.is_some())
    }

    /// The reply, once the work is done.
    pub fn reply(self) -> Reply {
        assert!(
            matches!(self.stage, Stage::Done),
            "a generation gives its reply when it is done"
        );
        Reply {
            tokens: self.sampled,
            reasoning: self.reasoning,
            finish: self.finish.expect("a done generation has a finish"),
            parsed: self.parsed.expect("a done generation has a parsed reply"),
            reasoning_stats: self.stats[0].finish(),
            content_stats: self.stats[1].finish(),
            head: self.head,
            phase: self.next_phase.filter(|_| self.finish == Some(Finish::MaxTokens)),
        }
    }

    /// The position of the next token of the reply. It is the counter of its draw (spec 11.2).
    fn position(&self) -> usize {
        self.prompt.len() + self.latent_steps() + self.sampled.len()
    }

    /// Draw the next token from a logit row. It changes nothing, so a row thread can do it before the pass ends.
    fn draw(&self, row: &[f32]) -> Result<Drawn, ServiceError> {
        let position = self.position();
        let failed = |error| ServiceError::internal(format!("the sample at position {position} failed: {error}"));
        let in_span = self.soft.as_ref().is_some_and(|run| match run.soft.plan.span {
            Span::All => true,
            Span::Think => self
                .parser
                .as_ref()
                .is_some_and(|parser| parser.phase() == Phase::Reasoning),
        });
        let (chosen, mix) = match (&self.forced, self.soft.as_ref().filter(|_| in_span)) {
            (Some(forced), _) => {
                let token = *forced
                    .get(self.sampled.len())
                    .ok_or_else(|| ServiceError::internal("a forced reply sampled past its text"))?;
                let (p, h) = token_stats(row, token).map_err(failed)?;
                (nagaya_model::sampler::Pick { token, p, h }, None)
            }
            (None, soft) => match soft {
                Some(run) => {
                    let plan = run.soft.plan;
                    let survivors = survivors_except(row, &self.settings, &self.dropped).map_err(failed)?;
                    let mix = match plan.map {
                        SoftMap::Moi { beta } => {
                            let chosen =
                                pick_except(row, &self.settings, position as u64, &self.dropped).map_err(failed)?;
                            soft::moi(&survivors, chosen.token, row.len(), plan.top, beta)
                        }
                        SoftMap::Gumbel { tau } => {
                            soft::gumbel(&survivors, plan.top, tau, self.settings.seed, position as u64)
                        }
                    };
                    let (p, h) = token_stats(row, mix.token()).map_err(failed)?;
                    let chosen = nagaya_model::sampler::Pick {
                        token: mix.token(),
                        p,
                        h,
                    };
                    (chosen, Some(mix))
                }
                None => (
                    pick_except(row, &self.settings, position as u64, &self.dropped).map_err(failed)?,
                    None,
                ),
            },
        };
        Ok((chosen, mix))
    }

    /// Sample the next token from a logit row, and give it to the parser and to the stream.
    fn sample(&mut self, row: &[f32]) -> Result<Want, ServiceError> {
        let position = self.position();
        let (chosen, mix) = match self.drawn.take() {
            Some((at, drawn)) => {
                // A draw of another position would give another token. Stop before the reply holds it (spec 8.5).
                assert_eq!(
                    at, position,
                    "a row thread drew position {at}, and the reply is at {position}"
                );
                drawn?
            }
            None => self.draw(row)?,
        };
        if let Some(tracing) = &mut self.tracing {
            let residual = tracing
                .residual
                .take()
                .ok_or_else(|| ServiceError::internal("a traced logit row came with no residual tap"))?;
            let lens = tracing.lens.take();
            tracing
                .trace
                .record(chosen.token, row, &residual, lens.as_deref())
                .map_err(|error| ServiceError::internal(format!("the trace at position {position}: {error}")))?;
        }
        let token = chosen.token;
        match self.take(chosen)? {
            Taken::Cancel => Ok(Want::Cancel),
            Taken::Ended(cut, parsed) => self.finish(cut, parsed),
            Taken::Next if self.drafting.is_some() && mix.is_none() => Ok(self.start_block(token)),
            Taken::Next => self.soft_feed(token, mix),
        }
    }

    /// Give a drawn token to the parser, the stats and the stream, and say whether the reply goes on.
    fn take(&mut self, chosen: nagaya_model::sampler::Pick) -> Result<Taken, ServiceError> {
        let parser = self
            .parser
            .as_mut()
            .expect("a parser reads the reply while it is sampled");
        let step = parser.push(chosen.token)?;
        let ended = parser.ended();
        self.sampled.push(chosen.token);
        match step.phase {
            Phase::Reasoning => {
                self.reasoning += 1;
                self.stats[0].push(chosen.p, chosen.h);
            }
            Phase::Content => self.stats[1].push(chosen.p, chosen.h),
            Phase::Call | Phase::Unknown => {}
        }
        let n = self.sampled.len();
        // The reply ends at this token when the parser ended it, or when it reaches a limit. A full context goes
        // before `max_tokens` (nagaya-api "Generations", `finish`).
        let end = if ended {
            Some(None)
        } else if self.prompt.len() + self.latent_steps() + n >= self.context_tokens {
            Some(Some(Finish::ContextFull))
        } else if n == self.max_tokens {
            Some(Some(Finish::MaxTokens))
        } else {
            None
        };
        if let Some(drafting) = &mut self.drafting {
            let mut stats = drafting.stats.lock().expect("the lock of the draft stats is poisoned");
            drafting
                .unscored
                .score(&mut stats, drafting.class, &self.sampled, end.is_some());
        }
        let mut piece = step.piece;
        let parsed = match end {
            Some(cut) => {
                let max_tokens = cut == Some(Finish::MaxTokens);
                let parser = self.parser.take().expect("a reply finishes once");
                self.next_phase = Some(parser.phase());
                let parsed = parser.finish(max_tokens);
                piece.push_str(&tail_text(&parsed, step.phase)?);
                Some(parsed)
            }
            None => None,
        };
        if let Some(events) = &self.events {
            let seconds = self.started.elapsed().as_secs_f64();
            let event = TokenEvent {
                id: chosen.token,
                piece,
                phase: step.phase,
                p: chosen.p,
                h: chosen.h,
                n: n as u64,
                tps: (seconds > 0.0).then(|| n as f64 / seconds),
            };
            // A closed stream cancels the reply (nagaya-api "Streams").
            if events.send(event).is_err() {
                return Ok(Taken::Cancel);
            }
        }
        match (end, parsed) {
            (Some(cut), Some(parsed)) => Ok(Taken::Ended(cut, parsed)),
            _ => Ok(Taken::Next),
        }
    }

    /// The feed of a sampled token: its soft row when the token takes one, or the token. With the span `think`, the
    /// token that ends the reasoning feeds as a token.
    fn soft_feed(&mut self, token: u32, mix: Option<Mix>) -> Result<Want, ServiceError> {
        let Some(mut mix) = mix else {
            return Ok(self.row_feed(vec![token], Kind::Decode));
        };
        let run = self.soft.as_mut().expect("a mix comes from the soft inputs");
        let ended = run.soft.plan.span == Span::Think
            && self
                .parser
                .as_ref()
                .is_none_or(|parser| parser.phase() != Phase::Reasoning);
        if ended {
            mix = Mix {
                weights: vec![(token, 1.0)],
            };
        }
        run.steps += 1;
        run.share += mix.share();
        if mix.is_token() {
            return Ok(self.row_feed(vec![token], Kind::Decode));
        }
        run.mixed += 1;
        let width = run.soft.width;
        let row = soft::row(&mix, width, |id| (run.soft.table)(id));
        let position = self.prompt.len() + self.latent_steps() + self.sampled.len() - 1;
        let (placeholder, meta) = self
            .family
            .latent_record(position, 1, width)
            .ok_or_else(|| ServiceError::internal("the family lost its latent rows after the request check"))?;
        Ok(Want::Latent {
            token: placeholder,
            meta,
            row,
            position,
            tap: false,
            fold: false,
            kind: Kind::Decode,
        })
    }

    /// The most drafts that the next block can check: the drafts of a call, the rows of a verify pass, and the tokens
    /// that `max_tokens` and `context_tokens` still allow after the anchor (DFlash2 design 1.3).
    fn draft_bound(&self) -> usize {
        let Some(drafting) = &self.drafting else { return 0 };
        let sampled = self.sampled.len();
        let position = self.prompt.len() + self.latent_steps() + sampled;
        let by_max_tokens = self.max_tokens.saturating_sub(sampled + 1);
        let by_context = self.context_tokens.saturating_sub(position + 1);
        (drafting.limits.max_k as usize)
            .min(drafting.max_rows.saturating_sub(1))
            .min(by_max_tokens)
            .min(by_context)
    }

    /// Start a block after `anchor`, the last sampled token. A block that can check no draft skips the drafter and
    /// verifies the anchor alone: a verify never joins a batch, so a drafting job never does (decided 2026-11-30, Q2).
    fn start_block(&mut self, anchor: u32) -> Want {
        let bound = self.draft_bound();
        let n = self.prompt.len() + self.latent_steps() + self.sampled.len() - 1;
        let drafting = self.drafting.as_mut().expect("a block belongs to a reply that drafts");
        drafting.block = Some(Block {
            n,
            drafts: Vec::new(),
            then: None,
        });
        if bound == 0 {
            return Want::Verify { tokens: vec![anchor] };
        }
        Want::Draft { anchor }
    }

    /// Choose the `K` of the block from the drafts' confidences, and ask for the verify pass of the anchor and the
    /// first `K` drafts. A draft call that gave no drafts makes a block of `K` 0, a plain step.
    fn verify(&mut self, drafted: Result<DraftOut, DraftError>) -> Result<Want, ServiceError> {
        let bound = self.draft_bound();
        let anchor = *self.sampled.last().expect("a block starts after a sampled token");
        let first = self.sampled.len();
        let drafting = self.drafting.as_mut().expect("a block belongs to a reply that drafts");
        let max_k = drafting.limits.max_k as usize;
        let k = match drafted {
            // A confidence outside [0, 1] breaks the ABI; it would land in a bin that it does not mean. The drafts
            // choose no token, so the block runs with no draft, and the line names the engine's defect.
            Ok(out)
                if out.tokens.len() == max_k
                    && out.confidence.len() == max_k
                    && out.confidence.iter().any(|c| !(0.0..=1.0).contains(c)) =>
            {
                tracing::warn!(
                    confidence = ?out.confidence,
                    "a block of drafts runs as a plain step: the engine gave a confidence outside [0, 1]"
                );
                0
            }
            Ok(out) if out.tokens.len() == max_k && out.confidence.len() == max_k => {
                let k = drafting
                    .stats
                    .lock()
                    .expect("the lock of the draft stats is poisoned")
                    .choose(drafting.class, &out.confidence, &drafting.limits)
                    .min(bound);
                let block = drafting
                    .block
                    .as_mut()
                    .expect("a verify follows the draft of its block");
                block.drafts = out.tokens[..k].to_vec();
                drafting.unscored.push(first, out);
                k
            }
            Ok(out) => {
                return Err(ServiceError::internal(format!(
                    "the engine gave {} drafts and {} confidences; it declares {max_k} of each",
                    out.tokens.len(),
                    out.confidence.len()
                )));
            }
            Err(DraftError::Refused(why) | DraftError::Failed(why)) => {
                tracing::warn!("a block of drafts runs as a plain step: the engine gave no drafts: {why}");
                0
            }
        };
        let block = drafting
            .block
            .as_ref()
            .expect("a verify follows the draft of its block");
        self.drafted |= k > 0 && !drafting.limits.rows_exact;
        let mut tokens = Vec::with_capacity(k + 1);
        tokens.push(anchor);
        tokens.extend(&block.drafts);
        Ok(Want::Verify { tokens })
    }

    /// Draw each row of the verify pass with the plain draw at its position, and give each token to the reply in
    /// order, while the token before a draft equals it. The block ends at the first refused draft, at its last row,
    /// or at the end of the reply; the slot then drops the rows after the last kept token's input.
    fn check_block(&mut self, rows: Vec<Vec<f32>>) -> Result<Want, ServiceError> {
        let drafts = self
            .drafting
            .as_ref()
            .and_then(|drafting| drafting.block.as_ref())
            .map(|block| block.drafts.clone())
            .ok_or_else(|| ServiceError::internal("a generation got the rows of a verify pass outside a block"))?;
        let k = drafts.len();
        if rows.len() != k + 1 {
            return Err(ServiceError::internal(format!(
                "a verify pass of {} tokens gave {} rows",
                k + 1,
                rows.len()
            )));
        }
        if self.drawn.is_some() {
            return Err(ServiceError::internal(
                "a row thread drew a row that a verify pass gives",
            ));
        }
        for (i, row) in rows.iter().enumerate() {
            // The plain draw: the row, the settings, the seed and the position of the token (spec 11.2, purpose 0).
            let (chosen, _) = self.draw(row)?;
            let token = chosen.token;
            match self.take(chosen)? {
                Taken::Cancel => return self.end_block(i, AfterBlock::Cancel),
                Taken::Ended(cut, parsed) => return self.end_block(i, AfterBlock::Finish(cut, parsed)),
                Taken::Next => {}
            }
            // The row after this one had the draft as its input. It is the true token's row only when they are equal.
            if i < k && drafts[i] == token {
                continue;
            }
            return self.end_block(i, AfterBlock::Draft(token));
        }
        unreachable!("the last row of a block ends it")
    }

    /// End a block at its row `j`: count it, and rewind the slot to the anchor and the kept drafts when the block
    /// checked a draft after row `j`. Every exit from a block passes through here.
    fn end_block(&mut self, j: usize, then: AfterBlock) -> Result<Want, ServiceError> {
        let drafting = self.drafting.as_mut().expect("a block belongs to a reply that drafts");
        let mut block = drafting.block.take().expect("a block ends once");
        let k = block.drafts.len();
        drafting
            .stats
            .lock()
            .expect("the lock of the draft stats is poisoned")
            .block(drafting.class, k, j, &drafting.limits);
        drafting.reply.add(k, j);
        if j < k {
            let to = block.n + j + 1;
            block.then = Some(then);
            drafting.block = Some(block);
            return Ok(Want::Truncate { to });
        }
        self.after_block(then)
    }

    /// The want after a block, once the slot holds only kept tokens.
    fn after_block(&mut self, then: AfterBlock) -> Result<Want, ServiceError> {
        match then {
            AfterBlock::Draft(token) => Ok(self.start_block(token)),
            AfterBlock::Finish(cut, parsed) => self.finish(cut, parsed),
            AfterBlock::Cancel => Ok(Want::Cancel),
        }
    }

    /// The truncate of a block is complete.
    fn truncated(&mut self) -> Result<Want, ServiceError> {
        let then = self
            .drafting
            .as_mut()
            .and_then(|drafting| drafting.block.take())
            .and_then(|block| block.then)
            .ok_or_else(|| ServiceError::internal("a generation got a truncate outside a block"))?;
        self.after_block(then)
    }

    /// Draft the reply with `drafting` (engine-abi "Drafts"). The job gives the same tokens with and without it.
    pub(crate) fn draft(&mut self, drafting: Drafting) {
        self.drafting = Some(drafting);
    }

    /// The feed of tokens whose last logit row the generation samples. A trace names the taps on its last pass. The
    /// passes are the same with or without the taps.
    fn row_feed(&self, tokens: Vec<u32>, kind: Kind) -> Want {
        match &self.tracing {
            Some(tracing) => Want::Tap {
                tokens,
                kind,
                lens: tracing.trace.plan().lens == nagaya_model::trace::Lens::Logit,
                fold: false,
            },
            None => Want::Feed {
                tokens,
                logits: true,
                kind,
            },
        }
    }

    /// The trace, once the work is done.
    pub fn take_trace(&mut self) -> Option<Trace> {
        self.tracing.take().map(|tracing| tracing.trace)
    }

    /// End the reply. `cut` names why a reply that did not end its turn stopped. `parsed` is the reply that the
    /// parser read.
    ///
    /// The reply of a continuation is the whole message: the open text as sent, then the new text, with nothing
    /// trimmed at the seam (nagaya-api "Continuations"). The head after a reply is the end of its closed rendering. The head
    /// after a reply that ended with `max_tokens` is the seam of its open rendering (spec 11.3c).
    fn finish(&mut self, cut: Option<Finish>, mut parsed: ParsedReply) -> Result<Want, ServiceError> {
        let finish = match cut {
            Some(cut) => cut,
            None if parsed.calls.is_empty() => Finish::EndTurn,
            None => Finish::ToolUse,
        };
        self.finish = Some(finish);
        if let Some(drafting) = &self.drafting {
            let r = drafting.reply;
            tracing::info!(
                class = ?drafting.class,
                tokens = self.sampled.len(),
                blocks = r.blocks,
                checked = r.checked,
                kept = r.kept,
                empty = r.empty,
                "the drafts of a reply"
            );
        }
        if let Some(open) = &self.open {
            parsed.reasoning.insert_str(0, open.reasoning.as_deref().unwrap_or(""));
            parsed.content.insert_str(0, open.text().unwrap_or(""));
        }
        let done = GenerationDone {
            finish,
            phase: self.next_phase,
            ..reply_done(&parsed, &self.call_ids(parsed.calls.len()))
        };
        let reply = match finish {
            Finish::MaxTokens => done.as_open_message(),
            _ => done.as_message(),
        };
        self.parsed = Some(parsed);
        let fed_soft_row = self.soft.as_ref().is_some_and(|run| run.mixed > 0);
        if self.heads == Heads::None || fed_soft_row || (self.heads == Heads::Decoded && (self.shared || self.drafted))
        {
            return Ok(self.done());
        }
        let Some(reply) = reply else {
            return Ok(self.done());
        };
        let mut context = self.context.clone();
        if self.open.is_some() {
            context.messages.pop();
        }
        context.messages.push(reply);
        let rendering = match self.family.render(&context, false) {
            Ok(rendering) => rendering,
            // A reply that the template does not render has no head.
            // A cut reply that fails its seam check has none.
            Err(FamilyError::Client(_)) => return Ok(self.done()),
            Err(error) => return Err(error.into()),
        };
        // A generation on an engine with a feed rule holds a decoded head (spec 6.14).
        if self.heads == Heads::Decoded {
            return self.decoded_head(&rendering, context.open().is_some(), context.messages.len() - 1);
        }
        if context.open().is_some() {
            return Ok(self.cut_head(&rendering, context.messages.len() - 1));
        }
        // The state has each seal that its build made. The closed rendering has the marked boundaries only, but the
        // plan of the prompt always ends with the last message, marked or not. So a seal that the closed rendering
        // lacks, such as the end of an unmarked user message, goes back in as a cut.
        let inserted: Vec<Boundary> = self
            .recipes
            .iter()
            .map(|recipe| recipe.boundary)
            .filter(|boundary| rendering.boundaries.iter().all(|b| b.tokens != boundary.tokens))
            .collect();
        let recipes = recipes_with_cuts(self.root, &rendering, &inserted)?;
        // The slot holds the prompt and each sampled token but the last.
        let fed = self.prompt.len() + self.sampled.len() - 1;
        let tokens = &rendering.tokens[..rendering.end];
        let in_slot = tokens.len() >= fed
            && tokens[..self.prompt.len()] == self.prompt[..]
            && tokens[self.prompt.len()..fed] == self.sampled[..self.sampled.len() - 1];
        let same_boundaries =
            recipes.len() == self.recipes.len() + 1 && recipes.iter().zip(&self.recipes).all(|(a, b)| a == b);
        if !same_boundaries || !in_slot || tokens.len() - fed > HEAD_FEED || tokens.len() > self.room {
            // A null head costs the next turn a feed of the whole reply. The line says which rule refused the head.
            tracing::debug!(
                same_boundaries,
                in_slot,
                rendered = tokens.len(),
                fed,
                room = self.room,
                "the reply holds no head: its closed rendering does not continue the state of the slot"
            );
            return Ok(self.done());
        }
        let last: &BoundaryRecipe = recipes.last().expect("a rendering has a boundary");
        self.stage = Stage::Head {
            recipe: last.recipe,
            boundary: last.boundary,
            alone: VecDeque::new(),
        };
        if tokens.len() == fed {
            return Ok(Want::Snapshot {
                recipe: last.recipe,
                reason: Reason::PrefillDone,
            });
        }
        Ok(Want::Feed {
            tokens: tokens[fed..].to_vec(),
            logits: false,
            kind: Kind::Prefill,
        })
    }

    /// Hold the head of a cut reply: a sealed snapshot at the seam of its open rendering, the position before its last
    /// token (spec 11.3c). A snapshot holds no logit row, so a continuation from the head feeds that last token for
    /// its first logit row. `rendering` is the open rendering of the reply, the message at index `message`.
    ///
    /// The recipe chains from the last seal of the state: the build feeds the prompt and samples with no seal. The
    /// slot holds the prompt and each sampled token but the last, and the job feeds the rest up to the seam.
    fn cut_head(&mut self, rendering: &Rendering, message: usize) -> Want {
        let tokens = &rendering.tokens[..rendering.end];
        let fed = self.prompt.len() + self.sampled.len() - 1;
        let Some(seam) = tokens.len().checked_sub(1) else {
            return self.done();
        };
        let (base, at) = self
            .recipes
            .last()
            .map_or((self.root, 0), |recipe| (recipe.recipe, recipe.boundary.tokens));
        let in_slot = seam >= fed
            && tokens[..self.prompt.len()] == self.prompt[..]
            && tokens[self.prompt.len()..fed] == self.sampled[..self.sampled.len() - 1];
        if !in_slot || seam - fed > HEAD_FEED || at >= seam {
            tracing::debug!(
                in_slot,
                seam,
                fed,
                sealed_at = at,
                "the cut reply holds no head: its open rendering does not continue the state of the slot"
            );
            return self.done();
        }
        // The family made the spans of this rendering, so a bad span is a defect of the family (spec 8.5).
        let recipe = range_recipe(&base, tokens, &rendering.media, at, seam)
            .unwrap_or_else(|error| panic!("the rendering of a reply has a bad media span: {error}"));
        self.stage = Stage::Head {
            recipe,
            boundary: Boundary { message, tokens: seam },
            alone: VecDeque::new(),
        };
        if seam == fed {
            return Want::Snapshot {
                recipe,
                reason: Reason::PrefillDone,
            };
        }
        Want::Feed {
            tokens: tokens[fed..seam].to_vec(),
            logits: false,
            kind: Kind::Prefill,
        }
    }

    /// Hold the decoded head of the reply (spec 6.14, "The decoded head"): a snapshot of the state with the decode
    /// rows of the reply, under the recipe of a decoded head. `rendering` is the rendering of the context with the
    /// reply, the message at index `message`. The head of a closed reply is the end of that rendering. The head of an
    /// `open` reply, which ended with `max_tokens`, is the seam of its open rendering (spec 11.3c).
    ///
    /// The slot holds the prompt and each sampled token but the last. The rule fed the prompt as one span from the
    /// last seal, and each sampled token had a pass alone. The job feeds the rest in the same way: the last sampled
    /// token and the closing tokens of the template, each in a pass alone. A rendering with other tokens than the
    /// slot holds has no head.
    fn decoded_head(&mut self, rendering: &Rendering, open: bool, message: usize) -> Result<Want, ServiceError> {
        let tokens = &rendering.tokens[..rendering.end];
        let prompt = self.prompt.len();
        let fed = prompt + self.sampled.len() - 1;
        let to = if open {
            tokens.len().saturating_sub(1)
        } else {
            tokens.len()
        };
        let in_slot = to >= fed
            && tokens[..prompt] == self.prompt[..]
            && tokens[prompt..fed] == self.sampled[..self.sampled.len() - 1];
        if !in_slot || to - fed > HEAD_FEED || to > self.room {
            tracing::debug!(
                in_slot,
                to,
                fed,
                room = self.room,
                "the reply holds no decoded head: its rendering does not continue the state of the slot"
            );
            return Ok(self.done());
        }
        let (base, at) = self
            .recipes
            .last()
            .map_or((self.root, 0), |recipe| (recipe.recipe, recipe.boundary.tokens));
        if at >= prompt {
            return Err(ServiceError::internal(format!(
                "the last seal of a reply is at token {at}, but its prompt ends at token {prompt}; the prompt has a \
                 token after its last seal"
            )));
        }
        let recipe = decoded_recipe(&base, tokens, &rendering.media, at, prompt, to)?;
        let mut seals: Vec<SealNote> = self
            .recipes
            .iter()
            .map(|seal| SealNote {
                tokens: seal.boundary.tokens,
                prompt: self.decoded.get(&seal.recipe).copied(),
            })
            .collect();
        seals.push(SealNote {
            tokens: to,
            prompt: Some(prompt),
        });
        self.note = Some(HeadNote {
            recipe,
            tokens: to,
            seals,
        });
        self.stage = Stage::Head {
            recipe,
            boundary: Boundary { message, tokens: to },
            alone: tokens[fed..to].iter().copied().collect(),
        };
        Ok(self.head_step())
    }

    /// The next want of the head: the feed of the next token that has a pass alone, then the snapshot.
    fn head_step(&mut self) -> Want {
        let Stage::Head { recipe, alone, .. } = &mut self.stage else {
            unreachable!("only the head stage takes a head step");
        };
        match alone.pop_front() {
            Some(token) => Want::Feed {
                tokens: vec![token],
                logits: false,
                kind: Kind::Decode,
            },
            None => Want::Snapshot {
                recipe: *recipe,
                reason: Reason::PrefillDone,
            },
        }
    }

    /// Feed the prompt after the build: the generation prompt, or the open message of a continuation.
    fn feed_prompt(&mut self) -> Result<Want, ServiceError> {
        let tokens = self.prompt[self.end..].to_vec();
        if tokens.is_empty() {
            return Err(ServiceError::internal(
                "the family rendered no generation prompt, so the reply has no first logit row",
            ));
        }
        // With latent steps, the pass of the last prompt token gives the residual (or fold) of the first latent row.
        if let Some(run) = &self.latent {
            let fold = run.plan.map.fold;
            self.stage = Stage::Latent;
            return Ok(Want::Tap {
                tokens,
                kind: Kind::Prefill,
                lens: false,
                fold,
            });
        }
        Ok(self.row_feed(tokens, Kind::Prefill))
    }

    fn done(&mut self) -> Want {
        self.stage = Stage::Done;
        Want::Done
    }

    /// The id of each call of the reply. The server names the calls (nagaya-api "Generations"). An id is a hash of the
    /// prompt and the reply, with the index of the call. Thus a reply that replays has the same ids, and the
    /// calls of a context with other tokens have other ids.
    fn call_ids(&self, count: usize) -> Vec<String> {
        let mut hasher = blake3::Hasher::new();
        hasher.update(b"nagaya call v1");
        hasher.update(&(self.prompt.len() as u64).to_le_bytes());
        for token in self.prompt.iter().chain(&self.sampled) {
            hasher.update(&token.to_le_bytes());
        }
        let hash = hasher.finalize();
        let stem: String = hash.as_bytes()[..8].iter().map(|byte| format!("{byte:02x}")).collect();
        (0..count).map(|index| format!("call_{stem}_{index}")).collect()
    }
}

/// The text that a parser released after the last token, for the step of that token.
///
/// nagaya-api: "A part's pieces join to its text in done". A token event has one phase, so the tail joins the last step
/// only in the phase of that step. Each marker of a family is one token, so a family never releases text of
/// another phase after the last token. Such text is a defect of the family library (spec 8.5).
pub(super) fn tail_text(parsed: &ParsedReply, phase: Phase) -> Result<String, ServiceError> {
    let mut text = String::new();
    for step in &parsed.tail {
        if step.piece.is_empty() {
            continue;
        }
        if step.phase != phase {
            return Err(ServiceError::internal(format!(
                "the reply parser released {:?} in the phase {:?} after a last token of the phase {phase:?}; \
                 a token event has one phase",
                step.piece, step.phase
            )));
        }
        text.push_str(&step.piece);
    }
    Ok(text)
}

/// The reply in nagaya-api's shape, with the defaults of the fields that the caller sets. Its message form is the assistant
/// message that a client appends. A reply with a call that did not parse has none: a client sends that call back as
/// text.
fn reply_done(parsed: &ParsedReply, ids: &[String]) -> GenerationDone {
    GenerationDone {
        model: String::new(),
        content: parsed.content.clone(),
        reasoning: parsed.reasoning.clone(),
        tool_calls: tool_calls(parsed, ids),
        finish: Finish::EndTurn,
        usage: Usage::default(),
        head: None,
        context: None,
        snapshots: Vec::new(),
        stats: None,
        decisions: Vec::new(),
        seed: None,
        phase: None,
        outputs: Vec::new(),
    }
}

/// The calls of a reply in nagaya-api's shape, with their ids.
pub(super) fn tool_calls(parsed: &ParsedReply, ids: &[String]) -> Vec<ReplyToolCall> {
    parsed
        .calls
        .iter()
        .zip(ids)
        .map(|(call, id)| match call {
            ReplyCall::Parsed { name, input } => ReplyToolCall::Parsed {
                id: id.clone(),
                name: name.clone(),
                input: input.clone(),
                stats: None,
            },
            ReplyCall::Malformed { text, error } => ReplyToolCall::Unparsed {
                id: id.clone(),
                name: None,
                raw: text.clone(),
                error: error.clone(),
                stats: None,
            },
        })
        .collect()
}

impl Then for GenerateThen {
    const NEEDS_STATE: bool = true;
    const REQUEST: &'static str = "generation";

    fn next(&mut self, got: Got) -> Result<Want, ServiceError> {
        match (&self.stage, got) {
            (Stage::Building, Got::Built(recipes)) => {
                self.stage = Stage::Sampling;
                self.recipes = recipes;
                self.feed_prompt()
            }
            // A continuation from a held seal in its open text, such as the head of a cut reply, feeds the rest.
            (Stage::Building, Got::Resumed(recipes)) => {
                self.stage = Stage::Sampling;
                self.end = recipes.last().expect("a resumed build has a seal").boundary.tokens;
                self.recipes = recipes;
                self.feed_prompt()
            }
            (Stage::Latent, Got::Tapped { row, residual, .. }) => self.latent_step(&row, &residual),
            (Stage::Latent, Got::Fed(Some(row))) => {
                self.end_latent(&row)?;
                self.sample(&row)
            }
            (Stage::Sampling, Got::Fed(Some(row))) if self.tracing.is_none() => self.sample(&row),
            (Stage::Sampling, Got::Drafted(drafted)) if self.drafting.is_some() => self.verify(drafted),
            (Stage::Sampling, Got::Rows(rows)) if self.drafting.is_some() => self.check_block(rows),
            (Stage::Sampling, Got::Copied) if self.drafting.is_some() => self.truncated(),
            (Stage::Sampling, Got::Tapped { row, residual, lens }) if self.tracing.is_some() => {
                let tracing = self.tracing.as_mut().expect("the arm holds a trace");
                tracing.residual = Some(f32s(&residual));
                tracing.lens = lens.as_deref().map(f32s);
                self.sample(&row)
            }
            (Stage::Head { .. }, Got::Fed(None)) => Ok(self.head_step()),
            (Stage::Head { boundary, .. }, Got::Held(id)) => {
                if id.is_none() {
                    tracing::debug!(
                        tokens = boundary.tokens,
                        "the reply holds no head: the store kept no snapshot of the state"
                    );
                }
                self.head = id.map(|id| (*boundary, id));
                Ok(self.done())
            }
            (_, got) => Err(ServiceError::internal(format!(
                "a generation got {got:?} where it did not expect it"
            ))),
        }
    }

    fn shared_pass(&mut self) {
        self.shared = true;
    }

    fn prepare(&mut self, row: &[f32]) {
        // Only the row that `next` samples as it is. A latent stage reads its row first, and a trace has no draw
        // without its taps.
        if matches!(self.stage, Stage::Sampling) && self.tracing.is_none() {
            self.drawn = Some((self.position(), self.draw(row)));
        }
    }
}

/// A seed for a request that sends none. It comes from the hasher keys of the standard library, which the
/// operating system seeds.
pub(crate) fn fresh_seed() -> u64 {
    let mut hasher = std::collections::hash_map::RandomState::new().build_hasher();
    hasher.write_u64(0);
    hasher.finish()
}

impl Service {
    /// Sample a reply after a context (nagaya-api "Generations").
    ///
    /// The route chose this service by the request's `model`. The generation builds its context, as a build does,
    /// and samples from the head. Each sampled token goes to `events` as it is sampled, when the caller streams. A
    /// full channel holds the reply back, and the reply drops no event. A closed receiver cancels the reply: the call
    /// gives [`ServiceError::Cancelled`] and holds no head.
    pub fn generate(
        &self,
        request: &GenerationRequest,
        events: Option<SyncSender<TokenEvent>>,
    ) -> Result<GenerationDone, ServiceError> {
        let (done, trace) = self.generate_traced(request, events, None)?;
        assert!(trace.is_none(), "a generation with no trace gives none");
        Ok(done)
    }

    /// Sample a reply after a context, as [`Service::generate`] does, and record its trace when `tracing` is given
    /// (`docs/lab.md`, "`trace`"). The trace changes no token and no member of the response.
    pub(crate) fn generate_traced(
        &self,
        request: &GenerationRequest,
        events: Option<SyncSender<TokenEvent>>,
        tracing: Option<Tracing>,
    ) -> Result<(GenerationDone, Option<Trace>), ServiceError> {
        let traced = tracing.is_some();
        let Prepared { mut then, parts, facts } = self.prepare(request, events, tracing, None)?;
        // A trace reads the taps of each pass, and a verify pass names none: a traced reply does not draft.
        if !traced && let Some(drafting) = self.drafting_for(&facts.settings, &parts) {
            then.draft(drafting);
        }
        // The checks passed, so the record of the context is held, also when the job fails (spec 11.13).
        self.hold_record(&request.context)?;
        let schedule = Schedule::of(request.class, request.priority);
        let _claim = self.claim(&parts.recipes);
        let finished = self.run_context(|tx| parts.body(then, tx), schedule, None)?;
        let note = finished.then.head_note();
        let (mut done, trace) = self.answer(finished, &facts);
        // The response names no head that the store lost, and the record names none then.
        let note = note.filter(|_| done.head.is_some());
        self.name_reply_with_head(&request.context, &mut done, note)?;
        Ok((done, trace))
    }

    /// The drafts of a generation, when it drafts (engine-abi "Drafts"; DFlash2 design 1.7): the engine declares
    /// `drafts`, the served model's `drafts` setting is on, the job runs a count of cycles that the drafter reads, and
    /// the request is greedy or sampled at or below `drafts_max_temperature`. The caller excludes the requests whose
    /// steps are not plain token steps: a trace, latent steps, soft inputs and a forced text.
    ///
    /// **Proposed**: an engine with a feed rule drafts only when it declares `rows_exact`. Its other verify rows would
    /// give other logit bits than its decode steps (spec 6.14, "Drafts"), so a drafted reply could have other tokens.
    fn drafting_for(&self, settings: &Settings, parts: &JobParts) -> Option<Drafting> {
        let stats = self.drafts.as_ref()?;
        let limits = &self.shared.limits;
        let draft_limits = limits.drafts.clone()?;
        if !self.config.drafts || !parts.mounts.is_empty() {
            return None;
        }
        if limits.feed.is_some() && !draft_limits.rows_exact {
            return None;
        }
        if !draft_limits.cycles.is_empty() {
            let count = limits.cycles.map(|cycles| cycles.resolve(parts.cycles))?;
            if !draft_limits.cycles.contains(&count) {
                tracing::debug!(
                    count,
                    "the reply does not draft: the drafter reads other counts of cycles"
                );
                return None;
            }
        }
        let class = Class::of(settings);
        if class == Class::Sampled && settings.temperature > self.config.drafts_max_temperature {
            return None;
        }
        let max_rows = (limits.max_logit_rows.min(limits.max_pass_inputs) as usize).min(self.shared.chunk);
        Some(Drafting::new(Arc::clone(stats), draft_limits, class, max_rows))
    }

    /// Check the latent steps of a request against the model (docs/lab.md, "Latent steps in a request"). A model with
    /// no tap `residual`, or a family with no latent rows, is a 400 that names `latent`.
    pub(crate) fn check_latent(&self, plan: &Latent, traced: bool) -> Result<(), ServiceError> {
        if traced {
            return Err(ServiceError::internal(
                "a generation with a trace takes no latent steps",
            ));
        }
        // The route sends a plan of 1 to MAX_STEPS steps. Another count is a defect of the route.
        if plan.steps == 0 || plan.steps > nagaya_model::latent::MAX_STEPS {
            return Err(ServiceError::internal(format!(
                "a plan of latent steps has {} steps; the route sends 1 to {}",
                plan.steps,
                nagaya_model::latent::MAX_STEPS
            )));
        }
        self.takes_latent(plan.map.width)?;
        let tap_name = plan.map.tap_name();
        if self.shared.limits.taps.iter().all(|tap| tap.name != tap_name) {
            return Err(Invalid::param(
                "latent",
                format!(
                    "nothing ran: the engine of {} has no tap `{tap_name}`, so it cannot run these latent steps; send \
                     the request with no latent",
                    self.config.model
                ),
            )
            .into());
        }
        Ok(())
    }

    /// Check that the model takes latent rows of `width` values: its engine has the tap `residual` or `fold`, and its
    /// family has latent rows. A fault is a 400 that names `latent`.
    pub(crate) fn takes_latent(&self, width: usize) -> Result<(), ServiceError> {
        let model = &self.config.model;
        if self
            .shared
            .limits
            .taps
            .iter()
            .all(|tap| tap.name != super::build::RESIDUAL_TAP && tap.name != super::build::FOLD_TAP)
        {
            return Err(Invalid::param(
                "latent",
                format!(
                    "nothing ran: the engine of {model} has no tap `{}` or `{}`, so it takes no latent steps; send the \
                     request with no latent",
                    super::build::RESIDUAL_TAP,
                    super::build::FOLD_TAP
                ),
            )
            .into());
        }
        if self.family.latent_record(0, 1, width).is_none() {
            return Err(Invalid::param(
                "latent",
                format!("nothing ran: the family of {model} has no latent rows; send the request with no latent"),
            )
            .into());
        }
        Ok(())
    }

    /// Run the one context of an ensemble as a generation, with its soft inputs, its forced text, or the stop of its
    /// latent steps. Give the finished job and the facts of its response (docs/lab.md, "Soft inputs in a request").
    pub(crate) fn run_single(
        &self,
        request: &GenerationRequest,
        latent: Option<Latent>,
        soft: Option<Soft>,
        forced: Option<Vec<u32>>,
    ) -> Result<(Finished<GenerateThen>, Facts), ServiceError> {
        let Prepared { mut then, parts, facts } = self.prepare(request, None, None, latent)?;
        if let Some(soft) = soft {
            then.soften(soft);
        }
        if let Some(tokens) = forced {
            then.force(tokens);
        }
        let schedule = Schedule::of(request.class, request.priority);
        let _claim = self.claim(&parts.recipes);
        let finished = self.run_context(|tx| parts.body(then, tx), schedule, None)?;
        Ok((finished, facts))
    }

    /// Check that the family of the model takes latent rows of `width` values, which carry soft inputs. A fault is a
    /// 400 that names `soft`.
    pub(crate) fn takes_soft(&self, width: usize) -> Result<(), ServiceError> {
        if self.family.latent_record(0, 1, width).is_none() {
            return Err(Invalid::param(
                "soft",
                format!(
                    "nothing ran: the family of {} has no latent rows, so it takes no soft inputs; send the request \
                     with no soft",
                    self.config.model
                ),
            )
            .into());
        }
        Ok(())
    }

    /// The tokens of a text in the family of the model. A text that the family refuses is a 400 that names `force`.
    pub(crate) fn tokens_of(&self, text: &str) -> Result<Vec<u32>, ServiceError> {
        let tokens = self.family.tokenize(text).map_err(|error| match error {
            FamilyError::Client(invalid) => Invalid::param("force", format!("nothing ran: {invalid}")).into(),
            other => ServiceError::from(other),
        })?;
        if tokens.is_empty() {
            return Err(Invalid::param(
                "force",
                "nothing ran: the text gives no token; send a text that is not empty",
            )
            .into());
        }
        Ok(tokens)
    }

    /// Sample a deterministic reply for summarize without writing to the context-record book unless `keep_record` is
    /// true (spec 11.20). Media pairs listed in `ephemeral` bypass the object store lookup and are supplied in memory
    /// by the family.
    pub fn generate_summarize(
        &self,
        request: &GenerationRequest,
        ephemeral: &std::collections::BTreeSet<(String, String)>,
        deadline: Option<Instant>,
        keep_record: bool,
    ) -> Result<GenerationDone, ServiceError> {
        let Prepared { mut then, parts, facts } = self.prepare_with_ephemeral(request, None, None, None, ephemeral)?;
        if let Some(drafting) = self.drafting_for(&facts.settings, &parts) {
            then.draft(drafting);
        }
        if keep_record {
            self.hold_record(&request.context)?;
        }
        let schedule = Schedule::of(request.class, request.priority);
        let _claim = self.claim(&parts.recipes);
        let finished = self.run_context(|tx| parts.body(then, tx), schedule, deadline)?;
        let note = finished.then.head_note();
        let (mut done, _trace) = self.answer(finished, &facts);
        if keep_record {
            let note = note.filter(|_| done.head.is_some());
            self.name_reply_with_head(&request.context, &mut done, note)?;
        }
        Ok(done)
    }

    /// Check a generation request, render its context, and plan its job (spec 11.3c). The work of the job is a
    /// [`GenerateThen`]; the ensemble of `docs/lab.md` wraps it.
    pub(crate) fn prepare(
        &self,
        request: &GenerationRequest,
        events: Option<SyncSender<TokenEvent>>,
        tracing: Option<Tracing>,
        latent: Option<Latent>,
    ) -> Result<Prepared, ServiceError> {
        let none = std::collections::BTreeSet::new();
        self.prepare_with_ephemeral(request, events, tracing, latent, &none)
    }

    pub(crate) fn prepare_with_ephemeral(
        &self,
        request: &GenerationRequest,
        events: Option<SyncSender<TokenEvent>>,
        tracing: Option<Tracing>,
        latent: Option<Latent>,
        ephemeral: &std::collections::BTreeSet<(String, String)>,
    ) -> Result<Prepared, ServiceError> {
        request.validate()?;
        let read =
            self.check_objects_with_ephemeral(&nagaya_api::objects::objects_of(&request.context.messages), ephemeral)?;
        if let Some(output) = &request.output {
            return Err(Invalid::param(
                "output.mime",
                format!(
                    "nothing ran: output.mime is {}, and {} writes text only; send the generation without output",
                    output.mime, self.config.model
                ),
            )
            .into());
        }
        if !request.decisions.is_empty() {
            return Err(Invalid::param(
                "decisions",
                "riding decisions need the ride capability, which this model does not have",
            )
            .into());
        }
        let context_tokens = self.config.context_tokens;
        let max_tokens = request.max_tokens as usize;
        if max_tokens > context_tokens {
            return Err(Invalid::param("max_tokens", format!("max_tokens is 1 to {context_tokens}")).into());
        }
        let sample = request.sample.clone().unwrap_or_default();
        let defaults = self.config.sample;
        let settings = Settings {
            temperature: sample.temperature.unwrap_or(defaults.temperature),
            top_p: sample.top_p.unwrap_or(defaults.top_p),
            top_k: sample.top_k.unwrap_or(defaults.top_k),
            min_p: sample.min_p.unwrap_or(defaults.min_p),
            seed: sample.seed.unwrap_or_else(fresh_seed),
        };
        settings
            .validate()
            .map_err(|error| Invalid::param("sample", error.to_string()))?;
        let context = &request.context;
        // An open message renders in place of the generation prompt, and the family checks its seams.
        let (rendering, mounts) = self.render_cartridges(context, true)?;
        let prompt = rendering.tokens.len();
        if let Some(plan) = &latent {
            self.check_latent(plan, tracing.is_some())?;
        }
        let steps = latent.as_ref().map_or(0, |plan| plan.steps);
        if prompt + steps >= context_tokens {
            return Err(ServiceError::ContextFull {
                prompt_tokens: (prompt + steps) as u64,
                context_tokens: context_tokens as u64,
            });
        }
        // The build makes the context and the generation feeds the generation prompt. A continuation builds the
        // context before its open message and feeds the open message (spec 11.3c). A base model whose rendering adds
        // no generation-prompt token builds boundaries strictly before the last message and feeds the trailing span.
        let trailing_prompt = context.open().is_none() && rendering.end == rendering.tokens.len();
        if trailing_prompt && rendering.tokens.is_empty() {
            return Err(Invalid::param(
                "messages",
                "nothing ran: the context rendered no tokens; send non-empty prompt text",
            )
            .into());
        }
        let built = match context.open() {
            Some(_) => self.open_plan(
                context,
                &rendering,
                &mounts.iter().map(|mount| mount.count).collect::<Vec<_>>(),
            )?,
            None if trailing_prompt => nagaya_model::continuation::trailing_prompt_plan(&rendering)?,
            None => Rendering {
                tokens: rendering.tokens[..rendering.end].to_vec(),
                end: rendering.end,
                boundaries: rendering.boundaries.clone(),
                control_text: Vec::new(),
                media: rendering.media.clone(),
            },
        };
        let steer = self.steer(context, "")?;
        let root = steer.root;
        // A plan with no boundary builds nothing, and the generation feeds the whole prompt.
        let recipes = super::plan_recipes(root, &built)?;
        let end = built.end;
        let room = (prompt + steps + max_tokens + HEAD_FEED).min(context_tokens);
        let tokens: Arc<[u32]> = built.tokens[..end].into();
        let starts = if context.open().is_some() || trailing_prompt {
            self.starts(root, context, &rendering.tokens, &built)?
        } else {
            self.starts(root, context, &built.tokens[..built.end], &built)?
        };
        let (cuts, extension, decoded) = (starts.cuts, starts.extension, starts.decoded);
        // The rows of each span of the prompt. A prompt with no build plan feeds its spans in the work.
        let media = self.media_rows(&rendering)?;
        let then = GenerateThen {
            family: Arc::clone(&self.family),
            context: context.clone(),
            open: context.open().cloned(),
            root,
            recipes: recipes.clone(),
            prompt: rendering.tokens.clone(),
            end,
            settings,
            max_tokens,
            context_tokens,
            room,
            parser: Some(self.family.reply_parser(ReplyStart::of(context), &context.tools)?),
            events,
            started: Instant::now(),
            stage: Stage::Building,
            sampled: Vec::new(),
            reasoning: 0,
            stats: [PartStats::default(); 2],
            finish: None,
            parsed: None,
            head: None,
            // A head names the tokens of the slot, and a latent row is not a token. So latent steps hold no head.
            heads: match (&latent, &self.shared.limits.feed) {
                (Some(_), _) => Heads::None,
                (None, _) if !mounts.is_empty() => Heads::None,
                (None, None) => Heads::Boundary,
                (None, Some(_)) => Heads::Decoded,
            },
            shared: false,
            decoded,
            note: None,
            next_phase: None,
            tracing,
            dropped: self
                .config
                .speech
                .as_ref()
                .map(|speech| speech.markers().to_vec())
                .unwrap_or_default(),
            latent: latent.map(|plan| LatentRun {
                plan,
                fed: 0,
                read: Vec::new(),
            }),
            soft: None,
            forced: None,
            drawn: None,
            drafting: None,
            drafted: false,
        };
        let parts = JobParts {
            mounts,
            shared: Arc::clone(&self.shared),
            tokens,
            recipes,
            room,
            media,
            cuts,
            extension,
            root,
            control: steer.control,
            layer_loop: steer.layer_loop,
            cycles: steer.cycles,
        };
        Ok(Prepared {
            then,
            parts,
            facts: Facts { prompt, settings, read },
        })
    }

    /// The response of a generation from its finished job.
    pub(crate) fn answer(
        &self,
        mut finished: Finished<GenerateThen>,
        facts: &Facts,
    ) -> (GenerationDone, Option<Trace>) {
        let Facts { prompt, settings, read } = facts.clone();
        let ids = finished
            .then
            .call_ids(finished.then.parsed.as_ref().map_or(0, |p| p.calls.len()));
        let trace = finished.then.take_trace();
        let reply = finished.then.reply();
        let mut held = super::held_boundaries(&finished.outcome);
        held.extend(reply.head);
        let kept = finished.outcome.kept as u64 + finished.outcome.cartridge.as_ref().map_or(0, |usage| usage.mounted);
        let snapshots = self.infos(&held);
        // The store can evict the head before the list is read. A response names only a head that it lists.
        let head = reply
            .head
            .map(|(_, id)| snapshot_id(&id))
            .filter(|head| snapshots.iter().any(|snapshot| snapshot.id == *head));
        let done = GenerationDone {
            model: self.config.model.clone(),
            content: reply.parsed.content.clone(),
            reasoning: reply.parsed.reasoning.clone(),
            tool_calls: tool_calls(&reply.parsed, &ids),
            finish: reply.finish,
            usage: Usage {
                prompt: prompt as u64,
                kept,
                fed: prompt as u64 - kept,
                completion: reply.tokens.len() as u64,
                reasoning: reply.reasoning,
                media: read,
            },
            head,
            context: None,
            snapshots,
            stats: Some(ReplyStats {
                reasoning: reply.reasoning_stats,
                content: reply.content_stats,
            }),
            decisions: Vec::new(),
            seed: Some(settings.seed),
            phase: reply.phase,
            outputs: Vec::new(),
        };
        (done, trace)
    }
}

/// A generation before its job: the work, the parts of the body, and the facts of the response.
pub(crate) struct Prepared {
    pub(crate) then: GenerateThen,
    pub(crate) parts: JobParts,
    pub(crate) facts: Facts,
}

/// The facts of a generation that its response names.
#[derive(Clone)]
pub(crate) struct Facts {
    pub(crate) prompt: usize,
    pub(crate) settings: Settings,
    pub(crate) read: MediaRead,
}

/// What the body of a generation job takes, other than its work.
pub(crate) struct JobParts {
    mounts: Vec<super::cartridges::Mount>,
    shared: Arc<Shared>,
    tokens: Arc<[u32]>,
    recipes: Vec<BoundaryRecipe>,
    room: usize,
    media: Arc<[nagaya_model::family::MediaInput]>,
    cuts: Vec<Cut>,
    extension: Option<Extension>,
    root: RecipeId,
    control: Option<JobControl>,
    layer_loop: Option<nagaya_abi::LayerLoop>,
    cycles: Option<u8>,
}

impl JobParts {
    /// The body of the job, with `then` as its work.
    pub(crate) fn body<T: Then>(self, then: T, tx: Sender<Result<Finished<T>, ServiceError>>) -> ContextBody<T> {
        ContextBody::with(self.shared, self.tokens, self.recipes, self.room, then, tx)
            .media(self.media)
            .cartridges(self.mounts)
            .cuts(self.cuts)
            .extension(self.extension)
            .control(self.root, self.control, self.layer_loop, self.cycles)
    }
}
