//! The drafting loop of a generation (engine-abi "Drafts"; milestone 37, stage d1 of the DFlash2 drafter). The engine
//! is the fake with a drafter whose drafts follow a truth with a seeded pattern of wrong drafts. Each test runs the same
//! requests on a served model with drafts off and on, and requires the same reply: the tokens and their statistics, the
//! stream, the finish, the usage and the head, whose snapshot id is the hash of the slot's bytes.

mod service_support;

use std::collections::BTreeMap;
use std::sync::mpsc;
use std::sync::{Arc, Mutex};

use nagaya::service::ServiceConfig;
use nagaya::service::drafts::{Class, DEPTHS};
use nagaya::service::error::ServiceError;
use nagaya_abi::fake::FakeDrafter;
use nagaya_abi::{DraftLimits, FeedRule};
use nagaya_api::context::Context;
use nagaya_api::generation::{Finish, GenerationDone, GenerationRequest, TokenEvent};
use nagaya_family_toy::ToyFamily;
use nagaya_model::family::Family;
use serde_json::{Value, json};
use service_support::{DraftLog, Fixture, Script, Seen, TermFactory};

fn ctx(thinking: bool, user: &str) -> Value {
    json!({"thinking": thinking, "tools": [{"name": "sh", "input_schema": {"type": "object"}}], "messages": [
        {"role": "system", "content": "You are a coding agent. Use the shell tool."},
        {"role": "user", "content": user, "snap": true},
    ]})
}

fn context(value: &Value) -> Context {
    serde_json::from_value(value.clone()).unwrap()
}

fn prompt(value: &Value) -> usize {
    ToyFamily::new().render(&context(value), true).unwrap().tokens.len()
}

fn request(value: &Value, max_tokens: u32, sample: Value) -> GenerationRequest {
    serde_json::from_value(json!({"model": "toy", "context": value, "max_tokens": max_tokens, "sample": sample}))
        .unwrap()
}

fn limits() -> DraftLimits {
    DraftLimits {
        max_k: 7,
        cycles: Vec::new(),
        block_cost: vec![1.0, 1.17, 1.29, 1.40, 1.51, 1.597, 1.683, 1.77],
        draft_cost: 0.3,
        rows_exact: true,
    }
}

/// The true tokens of the fake's drafter, by position: the tokens of the reply with drafts off.
#[derive(Clone, Default)]
struct Truth(Arc<Mutex<BTreeMap<u64, u32>>>);

impl Truth {
    fn set(&self, base: usize, tokens: &[u32]) {
        let mut map = self.0.lock().unwrap();
        map.clear();
        map.extend(tokens.iter().enumerate().map(|(k, t)| ((base + k) as u64, *t)));
    }
}

/// The pattern of a drafter: the chance of a right draft in 256ths, a depth that is always wrong, and the confidence
/// of each draft (`None`: seeded).
#[derive(Clone, Copy, Debug)]
struct Pattern {
    right: u32,
    wrong_at: Option<usize>,
    confidence: Option<f32>,
}

fn drafter(pattern: Pattern, truth: Option<&Truth>, rows_exact: bool) -> FakeDrafter {
    let truth = truth.map(|truth| {
        let map = Arc::clone(&truth.0);
        Arc::new(move |_slot: u32, position: u64| map.lock().unwrap().get(&position).copied())
            as nagaya_abi::fake::FakeTruth
    });
    FakeDrafter {
        seed: 0x5eed ^ u64::from(pattern.right),
        right: pattern.right,
        wrong_at: pattern.wrong_at,
        confidence: pattern.confidence,
        truth,
        ..FakeDrafter::new(DraftLimits { rows_exact, ..limits() })
    }
}

/// A served model on an engine with a drafter, with drafts on or off, and what its engine saw.
struct Model {
    fixture: Fixture,
    drafts: DraftLog,
    seen: Seen,
}

struct Setup {
    script: Script,
    feed: Option<FeedRule>,
    grain: Option<u64>,
    context_tokens: Option<usize>,
    rows_exact: bool,
}

impl Default for Setup {
    fn default() -> Self {
        Self {
            script: Script::default(),
            feed: None,
            grain: None,
            context_tokens: None,
            rows_exact: true,
        }
    }
}

fn model(on: bool, pattern: Pattern, truth: Option<&Truth>, setup: &Setup) -> Model {
    let drafts = DraftLog::default();
    let seen = Seen::default();
    let factory = TermFactory {
        drafter: Some(drafter(pattern, truth, setup.rows_exact)),
        drafts: drafts.clone(),
        seen: Some(seen.clone()),
        script: setup.script.clone(),
        feed: setup.feed,
        grain: setup.grain,
        interval_copies: if setup.grain.is_some() { 4 } else { 0 },
        ..TermFactory::toy()
    };
    let mut config = ServiceConfig::new("toy", service_support::ENGINE);
    config.drafts = on;
    // The sampled class drafts too, so that its replies are checked against drafts off.
    config.drafts_max_temperature = 2.0;
    if let Some(tokens) = setup.context_tokens {
        config.context_tokens = tokens;
    }
    Model {
        fixture: Fixture::with_factory(factory, 1 << 22, None, config),
        drafts,
        seen,
    }
}

/// The reply and its stream, with the time of each event removed.
type Run = Result<(Vec<TokenEvent>, GenerationDone), ServiceError>;

fn run(model: &Model, value: &Value, max_tokens: u32, sample: &Value) -> Run {
    let (tx, rx) = mpsc::sync_channel(1 << 16);
    let done = model
        .fixture
        .service
        .generate(&request(value, max_tokens, sample.clone()), Some(tx))?;
    let events = rx.try_iter().map(|event| TokenEvent { tps: None, ..event }).collect();
    Ok((events, done))
}

/// The parts of a reply that drafts must not change. The snapshot ids are hashes of the bytes of the slot.
fn key(run: &Run) -> Value {
    match run {
        Ok((events, done)) => json!({
            "events": events,
            "content": done.content,
            "reasoning": done.reasoning,
            "calls": done.tool_calls,
            "finish": done.finish,
            "usage": done.usage,
            "stats": done.stats,
            "phase": done.phase,
            "head": done.head,
            "snapshots": done.snapshots.iter().map(|s| s.id.clone()).collect::<Vec<_>>(),
        }),
        Err(error) => json!({ "error": format!("{error:?}") }),
    }
}

fn tokens(run: &Run) -> Vec<u32> {
    run.as_ref()
        .map(|(events, _)| events.iter().map(|e| e.id).collect())
        .unwrap_or_default()
}

/// The users of the contexts of the property runs: their prompts have different lengths.
const USERS: [&str; 3] = [
    "Delete the build directory, then rebuild.",
    "List the files.",
    "Find every TODO in the tree and count them by directory, then print the three largest counts.",
];

/// The requests of a property run: greedy and sampled, over seeds, contexts and `max_tokens`.
fn requests() -> Vec<(Value, u32, Value)> {
    let mut out = Vec::new();
    for seed in 0..12u64 {
        let value = ctx(seed % 2 == 0, USERS[seed as usize % USERS.len()]);
        let max_tokens = [40, 7, 1, 2, 9, 31][seed as usize % 6];
        out.push((value.clone(), max_tokens, json!({"temperature": 0})));
        out.push((value.clone(), max_tokens, json!({"temperature": 1.0, "seed": seed})));
        out.push((
            value,
            max_tokens,
            json!({"temperature": 0.7, "top_k": 20, "seed": seed * 31 + 1}),
        ));
    }
    out
}

const PATTERNS: [Pattern; 9] = [
    Pattern {
        right: 256,
        wrong_at: None,
        confidence: Some(0.99),
    },
    Pattern {
        right: 200,
        wrong_at: None,
        confidence: None,
    },
    Pattern {
        right: 96,
        wrong_at: None,
        confidence: None,
    },
    Pattern {
        right: 0,
        wrong_at: None,
        confidence: Some(0.99),
    },
    Pattern {
        right: 256,
        wrong_at: Some(0),
        confidence: Some(0.99),
    },
    Pattern {
        right: 256,
        wrong_at: Some(3),
        confidence: Some(0.99),
    },
    Pattern {
        right: 256,
        wrong_at: Some(6),
        confidence: Some(0.99),
    },
    // Right drafts with no confidence: the calibration learns that they are right, and the cut grows.
    Pattern {
        right: 256,
        wrong_at: None,
        confidence: Some(0.05),
    },
    // Wrong drafts with no confidence: every block is cut at K 0, a plain step after a draft.
    Pattern {
        right: 0,
        wrong_at: None,
        confidence: Some(0.05),
    },
];

/// The pattern whose blocks check no draft.
const NO_DRAFT: Pattern = PATTERNS[8];

/// Run each request with drafts off, then with drafts on under `pattern`, and require the same replies. The truth of
/// the drafter is the reply with drafts off. It gives the blocks that drafted at least one draft.
fn same_replies(pattern: Pattern, setup: &Setup, requests: &[(Value, u32, Value)]) -> usize {
    let truth = Truth::default();
    let off = model(false, pattern, Some(&truth), setup);
    let on = model(true, pattern, Some(&truth), setup);
    for (i, (value, max_tokens, sample)) in requests.iter().enumerate() {
        let plain = run(&off, value, *max_tokens, sample);
        truth.set(prompt(value), &tokens(&plain));
        let drafted = run(&on, value, *max_tokens, sample);
        assert_eq!(
            key(&drafted),
            key(&plain),
            "request {i} ({sample}, max_tokens {max_tokens}) under {pattern:?}"
        );
    }
    assert!(
        off.drafts.take().drafts.is_empty(),
        "a served model with drafts off drafts nothing"
    );
    let calls = on.drafts.take();
    for (_, before, after) in &calls.rewinds {
        assert!(after < before, "a rewind lowers the count: {before} to {after}");
    }
    let seen = on.seen.take();
    let multi = seen.iter().filter(|s| s.outputs.logit_rows.len() > 1).count();
    // On an engine with `rows_exact`, a verify pass asks for decode rows (`Segment::decode_rows`), with a logit row for
    // each token; no other pass does. On another engine no pass asks for them.
    for segment in &seen {
        if segment.outputs.logit_rows.len() > 1 {
            assert_eq!(
                segment.decode_rows, setup.rows_exact,
                "a verify pass of {:?} asks for decode rows when the drafts declare rows_exact",
                segment.positions
            );
        }
        if segment.decode_rows {
            assert_eq!(
                segment.outputs.logit_rows, segment.positions,
                "a verify pass reads every row"
            );
        }
    }
    assert!(
        off.seen.take().iter().all(|s| !s.decode_rows),
        "a served model with drafts off asks for no decode rows"
    );
    assert!(!calls.drafts.is_empty(), "the replies drafted under {pattern:?}");
    multi
}

#[test]
fn drafted_replies_equal_replies_without_drafts_over_seeds_and_patterns() {
    let requests = requests();
    for pattern in PATTERNS {
        let blocks = same_replies(pattern, &Setup::default(), &requests);
        if pattern.right == NO_DRAFT.right && pattern.confidence == NO_DRAFT.confidence {
            assert_eq!(blocks, 0, "{pattern:?} checks no draft");
        } else {
            assert!(blocks > 0, "{pattern:?} checks drafts");
        }
    }
}

#[test]
fn drafts_that_follow_the_fakes_own_greedy_chain_give_the_greedy_reply() {
    let setup = Setup::default();
    let pattern = PATTERNS[1];
    let off = model(false, pattern, None, &setup);
    let on = model(true, pattern, None, &setup);
    for (value, max_tokens, sample) in requests().iter().filter(|(_, _, s)| s["temperature"] == 0) {
        assert_eq!(
            key(&run(&on, value, *max_tokens, sample)),
            key(&run(&off, value, *max_tokens, sample))
        );
    }
    let calls = on.drafts.take();
    assert!(!calls.drafts.is_empty() && !calls.rewinds.is_empty());
}

fn bytes(text: &str) -> Vec<u32> {
    text.bytes().map(u32::from).collect()
}

/// A scripted reply: thinking, then an answer and the end of the turn, `length` tokens in all.
fn scripted_reply(length: usize) -> Vec<u32> {
    let mut reply = bytes("plan the work");
    reply.push(nagaya_toy::ENDTHINK);
    let answer = "abcdefghijklmnopqrstuvwxyz0123456789";
    reply.extend(bytes(
        &answer[..length.saturating_sub(reply.len() + 1).min(answer.len())],
    ));
    reply.push(nagaya_toy::END);
    reply
}

#[test]
fn a_stop_token_inside_a_block_ends_the_reply_there_and_the_head_is_the_same() {
    // Every draft right and confident: each block checks 7 drafts, so the end lands inside a block at each length.
    let pattern = PATTERNS[0];
    for length in 16..24 {
        let script = Script::default();
        let setup = Setup {
            script: script.clone(),
            ..Setup::default()
        };
        let value = ctx(true, USERS[0]);
        script.set(prompt(&value), scripted_reply(length));
        let truth = Truth::default();
        let off = model(false, pattern, Some(&truth), &setup);
        let on = model(true, pattern, Some(&truth), &setup);
        let plain = run(&off, &value, 64, &json!({"temperature": 0}));
        truth.set(prompt(&value), &tokens(&plain));
        let drafted = run(&on, &value, 64, &json!({"temperature": 0}));
        assert_eq!(key(&drafted), key(&plain), "length {length}");
        let (_, done) = drafted.unwrap();
        assert_eq!(done.finish, Finish::EndTurn);
        assert!(done.head.is_some(), "the drafted reply holds its head");
        // The first token comes from the prompt's pass, then each block gives 8: the last token of a block is the
        // reply's token 8, 16, 24. An end before it rewinds the slot to the reply but its last token.
        let calls = on.drafts.take();
        let sampled = done.usage.completion as usize;
        assert_eq!(sampled, length);
        if (length - 1) % 8 == 0 {
            assert!(
                calls.rewinds.is_empty(),
                "length {length} ends at the last row of a block"
            );
        } else {
            let last = calls.rewinds.last().expect("the end inside a block rewinds");
            assert_eq!(last.2 as usize, prompt(&value) + sampled - 1, "length {length}");
        }
    }
}

#[test]
fn max_tokens_and_the_context_end_a_reply_inside_a_block_and_no_verify_reaches_past_them() {
    let pattern = PATTERNS[0];
    let value = ctx(false, USERS[1]);
    let p = prompt(&value);
    for max_tokens in 1..12u32 {
        let script = Script::default();
        script.set(p, bytes("abcdefghijklmnopqrstuvwxyz"));
        let setup = Setup {
            script,
            ..Setup::default()
        };
        let truth = Truth::default();
        let off = model(false, pattern, Some(&truth), &setup);
        let on = model(true, pattern, Some(&truth), &setup);
        let plain = run(&off, &value, max_tokens, &json!({"temperature": 0}));
        truth.set(p, &tokens(&plain));
        let drafted = run(&on, &value, max_tokens, &json!({"temperature": 0}));
        assert_eq!(key(&drafted), key(&plain), "max_tokens {max_tokens}");
        assert_eq!(drafted.unwrap().1.finish, Finish::MaxTokens);
        // The slot holds the reply but its last token: no verify row is at or past that position.
        for segment in on.seen.take() {
            if segment.outputs.logit_rows.len() > 1 {
                let last = *segment.positions.last().unwrap() as usize;
                assert!(last + 2 <= p + max_tokens as usize, "max_tokens {max_tokens}: {last}");
            }
        }
    }
    for room in 1..10usize {
        let script = Script::default();
        script.set(p, bytes("abcdefghijklmnopqrstuvwxyz"));
        let setup = Setup {
            script,
            context_tokens: Some(p + room),
            ..Setup::default()
        };
        let truth = Truth::default();
        let off = model(false, pattern, Some(&truth), &setup);
        let on = model(true, pattern, Some(&truth), &setup);
        let plain = run(&off, &value, room as u32, &json!({"temperature": 0}));
        truth.set(p, &tokens(&plain));
        let drafted = run(&on, &value, room as u32, &json!({"temperature": 0}));
        assert_eq!(key(&drafted), key(&plain), "room {room}");
        assert_eq!(drafted.unwrap().1.finish, Finish::ContextFull);
        for segment in on.seen.take() {
            if segment.outputs.logit_rows.len() > 1 {
                let last = *segment.positions.last().unwrap() as usize;
                assert!(last + 2 <= p + room, "room {room}: {last}");
            }
        }
    }
}

#[test]
fn a_cancel_inside_a_block_rewinds_first_and_holds_nothing() {
    let pattern = PATTERNS[0];
    let value = ctx(false, USERS[0]);
    let p = prompt(&value);
    let script = Script::default();
    script.set(p, bytes("abcdefghijklmnopqrstuvwxyz"));
    let setup = Setup {
        script,
        ..Setup::default()
    };
    let truth = Truth::default();
    truth.set(p, &bytes("abcdefghijklmnopqrstuvwxyz"));
    let on = model(true, pattern, Some(&truth), &setup);
    on.fixture
        .service
        .build(&context(&value), false, Default::default())
        .unwrap();
    // The first token comes from the prompt's pass; the first block checks 7 drafts, tokens 2 to 9 of the reply.
    for taken in [2usize, 4, 7] {
        let entries = on.fixture.entries();
        let (tx, rx) = mpsc::sync_channel(0);
        let reader = std::thread::spawn(move || {
            for _ in 0..taken {
                rx.recv().unwrap();
            }
        });
        let error = on
            .fixture
            .service
            .generate(&request(&value, 64, json!({"temperature": 0})), Some(tx))
            .unwrap_err();
        reader.join().unwrap();
        assert_eq!(error, ServiceError::Cancelled, "after {taken} events");
        assert_eq!(on.fixture.entries(), entries, "a cancelled reply holds nothing");
        assert_eq!(on.fixture.service.free_slots(), 3);
        // The token that found the stream closed is the reply's token `taken`; the slot kept the tokens before it.
        let calls = on.drafts.take();
        let last = *calls.rewinds.last().expect("the cancel inside a block rewinds");
        assert_eq!(last.2 as usize, p + taken, "after {taken} events");
        let last_draft = calls.drafts.last().unwrap();
        assert!(last_draft.1 < last.1, "no draft after the rewind of the cancel");
    }
}

#[test]
fn the_calibration_scores_drafts_beyond_the_cut() {
    // A confidence of 0.05 cuts the first blocks at K 0, but the reply's tokens score all 7 drafts of each block.
    let pattern = PATTERNS[7];
    let value = ctx(false, USERS[0]);
    let p = prompt(&value);
    let script = Script::default();
    script.set(p, bytes("abcdefghijklmnopqrstuvwxyz"));
    let setup = Setup {
        script,
        ..Setup::default()
    };
    let truth = Truth::default();
    truth.set(p, &bytes("abcdefghijklmnopqrstuvwxyz"));
    let on = model(true, pattern, Some(&truth), &setup);
    let before = on.fixture.service.draft_stats().unwrap();
    let (_, done) = run(&on, &value, 20, &json!({"temperature": 0})).unwrap();
    assert_eq!(done.usage.completion, 20);
    let after = on.fixture.service.draft_stats().unwrap();
    let (b, a) = (before.class(Class::Greedy), after.class(Class::Greedy));
    assert!(a.blocks > 0);
    for d in 0..DEPTHS {
        let (n0, h0) = b.calibration.counts(d, 0);
        let (n1, h1) = a.calibration.counts(d, 0);
        assert!(n1 > n0 && h1 > h0, "depth {} scored right drafts: {n0} to {n1}", d + 1);
    }
    // At most `checked / 7` blocks checked their 7th draft, and more blocks than that scored it.
    let scored = a.calibration.counts(DEPTHS - 1, 0).0 - b.calibration.counts(DEPTHS - 1, 0).0;
    assert!(
        scored > (a.checked / DEPTHS as u64) as f64,
        "{scored} scores of the 7th draft, {} drafts checked in {} blocks",
        a.checked,
        a.blocks
    );
    assert_eq!(after.class(Class::Sampled), before.class(Class::Sampled));
}

#[test]
fn interval_copies_follow_a_drafted_reply_at_its_kept_counts() {
    let setup = Setup {
        grain: Some(4),
        ..Setup::default()
    };
    let requests: Vec<_> = requests().into_iter().filter(|(_, max, _)| *max > 8).collect();
    assert!(same_replies(PATTERNS[1], &setup, &requests) > 0);
}

/// An engine whose drafts do not declare `rows_exact` and that has no feed rule drafts too: its block rows are its
/// decode rows. Its verify passes are plain segments, since it refuses decode rows.
#[test]
fn without_rows_exact_and_with_no_feed_rule_the_verify_pass_is_a_plain_segment() {
    let setup = Setup {
        rows_exact: false,
        ..Setup::default()
    };
    let requests: Vec<_> = requests().into_iter().take(9).collect();
    for pattern in [PATTERNS[0], PATTERNS[1], PATTERNS[5]] {
        assert!(
            same_replies(pattern, &setup, &requests) > 0,
            "{pattern:?} checks drafts"
        );
    }
}

/// Spec 6.14, "The exception for drafts": on an engine whose drafts declare `rows_exact`, a drafted reply keeps its
/// decoded head, the head of the reply with drafts off.
#[test]
fn on_an_engine_with_a_feed_rule_and_rows_exact_a_drafted_reply_holds_its_decoded_head() {
    let feed = Some(FeedRule {
        block: 64,
        decode_rows_alone: false,
    });
    let value = ctx(true, USERS[0]);
    let p = prompt(&value);
    let reply = scripted_reply(20);
    for (pattern, drafts_a_draft) in [(PATTERNS[0], true), (NO_DRAFT, false)] {
        let script = Script::default();
        script.set(p, reply.clone());
        let setup = Setup {
            script,
            feed,
            ..Setup::default()
        };
        let truth = Truth::default();
        truth.set(p, &reply);
        let off = model(false, pattern, Some(&truth), &setup);
        let on = model(true, pattern, Some(&truth), &setup);
        let (plain_events, plain) = run(&off, &value, 64, &json!({"temperature": 0})).unwrap();
        let (events, drafted) = run(&on, &value, 64, &json!({"temperature": 0})).unwrap();
        assert_eq!(events, plain_events);
        assert!(plain.head.is_some(), "the reply with drafts off holds its decoded head");
        assert_eq!(drafted.head, plain.head, "{pattern:?}");
        let ids = |done: &GenerationDone| done.snapshots.iter().map(|s| s.id.clone()).collect::<Vec<_>>();
        assert_eq!(ids(&drafted), ids(&plain), "{pattern:?}");
        let verified = on
            .seen
            .take()
            .iter()
            .filter(|s| s.positions.len() > 1 && s.decode_rows)
            .count();
        assert_eq!(
            verified > 0,
            drafts_a_draft,
            "{pattern:?}: a verify pass checked a draft"
        );
    }
    // An engine with a feed rule that does not declare `rows_exact` does not draft.
    let script = Script::default();
    script.set(p, reply.clone());
    let setup = Setup {
        script,
        feed,
        rows_exact: false,
        ..Setup::default()
    };
    let on = model(true, PATTERNS[0], None, &setup);
    let (_, done) = run(&on, &value, 64, &json!({"temperature": 0})).unwrap();
    assert!(done.head.is_some());
    assert!(on.drafts.take().drafts.is_empty());
}

#[test]
fn a_sampled_request_above_the_threshold_does_not_draft() {
    let pattern = PATTERNS[0];
    let truth = Truth::default();
    let on = model(true, pattern, Some(&truth), &Setup::default());
    let value = ctx(false, USERS[0]);
    run(&on, &value, 12, &json!({"temperature": 2.5, "seed": 3})).unwrap();
    assert!(on.drafts.take().drafts.is_empty(), "2.5 is above the threshold of 2");
    run(&on, &value, 12, &json!({"temperature": 2.0, "seed": 3})).unwrap();
    assert!(!on.drafts.take().drafts.is_empty(), "2.0 is at the threshold");
    // The default threshold is 0: only greedy requests draft.
    assert_eq!(ServiceConfig::new("toy", "toy").drafts_max_temperature, 0.0);
    assert!(ServiceConfig::new("toy", "toy").drafts);
}

#[test]
fn a_confidence_outside_0_to_1_checks_no_draft_and_changes_no_token() {
    for confidence in [1.5, f32::NAN, -0.1] {
        let pattern = Pattern {
            right: 256,
            wrong_at: None,
            confidence: Some(confidence),
        };
        let requests: Vec<_> = requests().into_iter().take(6).collect();
        assert_eq!(
            same_replies(pattern, &Setup::default(), &requests),
            0,
            "a confidence of {confidence} checks no draft"
        );
    }
}
