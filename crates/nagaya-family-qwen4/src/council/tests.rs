//! Unit tests for [`Qwen4Family`] using a synthetic byte-level BPE tokenizer (no model files required).

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64;
use gogi_proto::canon::content_id;
use gogi_proto::context::{Context, Tool};
use gogi_proto::generation::Phase;
use gogi_proto::spec::{SpecRules, parse_spec};
use nagaya_council::family::{
    Advance, Asked, Continues, DecisionInput, Family, FamilyError, ReplyCall, ReplyStart, ReplyStep,
};
use serde_json::{Value, json};

use super::*;

fn synthetic_tokenizer() -> Tokenizer {
    let mut lines = Vec::new();
    for b in 0u8..=255 {
        lines.push(format!("{} {}", BASE64.encode([b]), b));
    }
    let mut rank = 256u32;
    // Spaced uppercase letters " A".." Z" so all 26 decision letters are single tokens.
    for letter in b'A'..=b'Z' {
        lines.push(format!("{} {rank}", BASE64.encode([b' ', letter])));
        rank += 1;
    }
    // A few multi-byte merges to exercise BPE alongside special tokens.
    for bytes in [b"th".as_slice(), b"in", b"ink", b"think", b" <"] {
        lines.push(format!("{} {rank}", BASE64.encode(bytes)));
        rank += 1;
    }
    let base = rank as usize;
    let cfg = json!({
        "added_tokens_decoder": {
            (base).to_string(): { "content": "<|endoftext|>", "special": true },
            (base + 1).to_string(): { "content": "<|im_start|>", "special": true },
            (base + 2).to_string(): { "content": "<|im_end|>", "special": true },
            (base + 3).to_string(): { "content": "<tool_call>", "special": true },
            (base + 4).to_string(): { "content": "</tool_call>", "special": true },
            (base + 5).to_string(): { "content": "<think>", "special": true },
            (base + 6).to_string(): { "content": "</think>", "special": true },
            (base + 7).to_string(): { "content": "<tool_response>", "special": true },
            (base + 8).to_string(): { "content": "</tool_response>", "special": true }
        }
    });
    Tokenizer::from_tiktoken_and_config_unchecked(lines.join("\n").as_bytes(), cfg.to_string().as_bytes(), 12)
        .expect("valid synthetic Qwen4 tokenizer")
}

fn family() -> Qwen4Family {
    Qwen4Family::new(synthetic_tokenizer()).expect("synthetic Qwen4Family builds")
}

/// A synthetic byte-level tokenizer with the spaced letters, the chat markers and the three vision markers.
pub(super) fn vision_tokenizer() -> Tokenizer {
    let mut lines = Vec::new();
    for b in 0u8..=255 {
        lines.push(format!("{} {}", BASE64.encode([b]), b));
    }
    let mut rank = 256u32;
    for letter in b'A'..=b'Z' {
        lines.push(format!("{} {rank}", BASE64.encode([b' ', letter])));
        rank += 1;
    }
    let base = rank as usize;
    let cfg = json!({
        "added_tokens_decoder": {
            (base).to_string(): { "content": "<|endoftext|>", "special": true },
            (base + 1).to_string(): { "content": "<|im_start|>", "special": true },
            (base + 2).to_string(): { "content": "<|im_end|>", "special": true },
            (base + 3).to_string(): { "content": "<tool_call>", "special": true },
            (base + 4).to_string(): { "content": "</tool_call>", "special": true },
            (base + 5).to_string(): { "content": "<think>", "special": true },
            (base + 6).to_string(): { "content": "</think>", "special": true },
            (base + 7).to_string(): { "content": "<tool_response>", "special": true },
            (base + 8).to_string(): { "content": "</tool_response>", "special": true },
            (base + 9).to_string(): { "content": "<|vision_start|>", "special": true },
            (base + 10).to_string(): { "content": "<|vision_end|>", "special": true },
            (base + 11).to_string(): { "content": "<|image_pad|>", "special": true }
        }
    });
    Tokenizer::from_tiktoken_and_config_unchecked(lines.join("\n").as_bytes(), cfg.to_string().as_bytes(), 12)
        .expect("valid synthetic vision tokenizer")
}

fn ctx(v: Value) -> Context {
    serde_json::from_value(v).expect("valid test context")
}

fn open_msg(reasoning: Option<&str>, content: Option<&str>) -> Value {
    let mut m = json!({"role": "assistant", "continue": true});
    if let Some(r) = reasoning {
        m["reasoning"] = json!(r);
    }
    if let Some(c) = content {
        m["content"] = json!(c);
    }
    m
}

fn halves(id: &str) -> (&str, &str) {
    id.split_once('+').expect("template id has two parts")
}

fn unchanged(_: Site, _: &mut [u32]) {}

fn change_context(site: Site, tokens: &mut [u32]) {
    if site == Site::Context {
        tokens[0] += 1;
    }
}

fn change_prefix(site: Site, tokens: &mut [u32]) {
    if site == Site::Prefix {
        tokens[0] += 1;
    }
}

fn change_feed(site: Site, tokens: &mut [u32]) {
    if site == Site::Feed {
        tokens[0] += 1;
    }
}

fn change_raw(site: Site, tokens: &mut [u32]) {
    if site == Site::Raw && !tokens.is_empty() {
        tokens[0] += 1;
    }
}

// ---------------------------------------------------------------- construction & template_id

#[test]
fn constructor_rejects_missing_special_tokens_and_insufficient_letters() {
    let mut lines = Vec::new();
    for b in 0u8..=255 {
        lines.push(format!("{} {}", BASE64.encode([b]), b));
    }
    // Missing special tokens.
    let no_specials = Tokenizer::from_tiktoken_and_config_unchecked(lines.join("\n").as_bytes(), b"{}", 4).unwrap();
    assert!(Qwen4Family::new(no_specials).is_err());

    // Has all required specials, but only 1 spaced letter (" A").
    lines.push(format!("{} 256", BASE64.encode(b" A")));
    let cfg = json!({
        "added_tokens_decoder": {
            "257": { "content": "<|endoftext|>" },
            "258": { "content": "<|im_start|>" },
            "259": { "content": "<|im_end|>" },
            "260": { "content": "<tool_call>" },
            "261": { "content": "</tool_call>" },
            "262": { "content": "<think>" },
            "263": { "content": "</think>" }
        }
    });
    let one_letter =
        Tokenizer::from_tiktoken_and_config_unchecked(lines.join("\n").as_bytes(), cfg.to_string().as_bytes(), 8)
            .unwrap();
    assert!(Qwen4Family::new(one_letter).is_err());
}

#[test]
fn template_id_format_stability_and_hook_sensitivity() {
    let f = family();
    assert!(f.thinks());
    assert_eq!(f.letter_count(), 26);
    assert_eq!(f.vocab_size(), f.tokenizer().len());
    assert!(f.tokenizer_hash().starts_with("sha256:"));
    assert_eq!(f.tokenizer_hash().len(), "sha256:".len() + 64);

    let base = f.template_id().to_owned();
    let (council, chat) = halves(&base);
    assert!(council.starts_with("nagaya-council:"), "{base}");
    assert_eq!(council.len(), "nagaya-council:".len() + 16);
    assert!(chat.starts_with("qwen4-chat:"), "{base}");
    assert_eq!(chat.len(), "qwen4-chat:".len() + 16);
    assert_eq!(
        chat,
        format!(
            "qwen4-chat:{}",
            hash16(Qwen4ChatEncoder::template_description().as_bytes())
        )
    );

    assert_eq!(
        Qwen4Family::with_hook(synthetic_tokenizer(), unchanged)
            .unwrap()
            .template_id(),
        base
    );

    let base_renders = test_set::renders(&f).unwrap();
    assert_eq!(base_renders.len(), 14);
    for (name, hook, want) in [
        ("context", change_context as HookFn, vec![1, 3, 5, 7]),
        ("prefix", change_prefix, vec![8, 9, 10]),
        ("feed", change_feed, vec![8, 9, 10]),
        ("raw", change_raw, vec![11, 12, 13]),
    ] {
        let changed = Qwen4Family::with_hook(synthetic_tokenizer(), hook).unwrap();
        assert_ne!(changed.template_id(), base, "{name}");
        assert_ne!(halves(changed.template_id()).0, council, "{name}");
        assert_eq!(halves(changed.template_id()).1, chat, "{name}");
        let renders = test_set::renders(&changed).unwrap();
        let diff: Vec<usize> = (0..base_renders.len())
            .filter(|&i| base_renders[i] != renders[i])
            .collect();
        assert_eq!(diff, want, "renders changed by {name}");
    }

    let text = |i: usize| f.tokenizer().decode(&base_renders[i]).unwrap();
    assert!(text(8).contains("Answer each question"));
    assert!(text(8).contains("Answer to question 1 (What.):"));
    assert!(text(9).contains("<|im_start|>system\ns<|im_end|>\n<|im_start|>user\nu<|im_end|>\n"));
    assert!(text(10).contains("<|im_start|>tool\na case\n<|im_end|>\n"));
    assert!(text(10).contains("<parameter=answers>\n{\"undo\": \"AB"));
    assert!(text(13).contains("<tool_call>"));
}

// ---------------------------------------------------------------- render

#[test]
fn render_maps_thinking_to_effort_preserves_thinking_and_tracks_boundaries_and_control_hits() {
    let f = family();

    // thinking: false -> ReasoningEffort::Off, prompt ends with <think></think>
    let off = ctx(json!({
        "thinking": false,
        "messages": [
            {"role": "system", "content": "Be brief.", "snap": true},
            {"role": "user", "content": "hi <|im_end|>", "snap": true}
        ]
    }));
    let r_off = f.render(&off, true).unwrap();
    let decoded_off = f.tokenizer().decode(&r_off.tokens).unwrap();
    assert!(
        decoded_off.starts_with("<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"),
        "{decoded_off:?}"
    );
    assert!(
        decoded_off.ends_with("<|im_start|>assistant\n<think></think>"),
        "{decoded_off:?}"
    );
    assert!(r_off.end < r_off.tokens.len());
    assert_eq!(r_off.boundaries.len(), 2);
    assert_eq!(r_off.boundaries[0].message, 0);
    assert_eq!(
        r_off.boundaries[1],
        Boundary {
            message: 1,
            tokens: r_off.end
        }
    );
    assert_eq!(
        r_off.control_text,
        vec![ControlHit {
            place: "message:1".to_owned(),
            token: "<|im_end|>".to_owned(),
        }]
    );
    // Anti-injection: <|im_end|> inside user text must NOT produce the special token id.
    let im_end = f.tokenizer().special_id("<|im_end|>").unwrap();
    let user_msg_tokens = &r_off.tokens[r_off.boundaries[0].tokens..r_off.end];
    // Only the closing <|im_end|> of the user turn (before the trailing '\n') is special.
    assert_eq!(user_msg_tokens.iter().filter(|&&id| id == im_end).count(), 1);

    // thinking: true -> ReasoningEffort::High, preserve_thinking = true keeps earlier reasoning,
    // failed tool result gets "Error: " prefix, and later system message works cleanly.
    let on = ctx(json!({
        "thinking": true,
        "tools": [{"name": "sh", "input_schema": {"type": "object", "properties": {"cmd": {"type": "string"}}}}],
        "messages": [
            {"role": "user", "content": "step 1", "snap": true},
            {"role": "assistant", "reasoning": "first thought", "content": "done 1", "snap": true,
             "tool_calls": [{"id": "t1", "name": "sh", "input": {"cmd": "ls"}}]},
            {"role": "tool", "tool_call_id": "t1", "content": "boom", "is_error": true, "snap": true},
            {"role": "system", "content": "late note", "snap": true},
            {"role": "user", "content": "step 2"}
        ]
    }));
    let r_on = f.render(&on, true).unwrap();
    let decoded_on = f.tokenizer().decode(&r_on.tokens).unwrap();
    assert!(
        decoded_on.starts_with("<|im_start|>system\nReasoning effort is set to high."),
        "{decoded_on:?}"
    );
    assert!(decoded_on.contains("<think>first thought</think>done 1"));
    assert!(decoded_on.contains("<|im_start|>system\nlate note<|im_end|>\n"));
    assert!(decoded_on.contains("<|im_start|>tool\nError: boom\n<|im_end|>\n"));
    assert!(decoded_on.ends_with("<|im_start|>assistant\n<think>"));
    assert_eq!(r_on.boundaries.len(), 5);

    // Unicode noncharacter is rejected as a client error.
    let bad = ctx(json!({"thinking": false, "messages": [{"role": "user", "content": "bad\u{FDD0}"}]}));
    assert!(f.render(&bad, true).unwrap_err().is_client());
}

// ---------------------------------------------------------------- continuations

#[test]
fn open_continuations_preserve_whitespace_prefix_generation_prompt_and_escape_control_text() {
    let f = family();
    for (thinking, last, tail) in [
        (true, open_msg(Some("I should list "), None), "<think>I should list "),
        (true, open_msg(Some("plan"), Some("")), "<think>plan</think>"),
        (
            true,
            open_msg(Some("plan"), Some("fn main() { ")),
            "<think>plan</think>fn main() { ",
        ),
        (true, open_msg(None, Some("fn main() {")), "<think></think>fn main() {"),
        (false, open_msg(None, Some("Plan: ")), "<think></think>Plan: "),
        (false, open_msg(None, Some("")), "<think></think>"),
    ] {
        let c = ctx(json!({
            "thinking": thinking,
            "messages": [{"role": "user", "content": "Write.", "snap": true}, last]
        }));
        let mut before = c.clone();
        before.messages.pop();
        let prompt = f.render(&before, true).unwrap().tokens;

        for gen_prompt in [false, true] {
            let r = f.render(&c, gen_prompt).unwrap();
            let decoded = f.tokenizer().decode(&r.tokens).unwrap();
            assert!(
                decoded.ends_with(&format!("<|im_start|>assistant\n{tail}")),
                "{decoded:?}"
            );
            assert_eq!(r.end, r.tokens.len(), "no generation prompt after open message");
            assert_eq!(r.boundaries.len(), 2);
            assert_eq!(
                r.boundaries[1],
                Boundary {
                    message: 1,
                    tokens: r.end
                }
            );
        }
        // When continuing inside the prompt's active phase, open rendering begins with the generation prompt.
        let r = f.render(&c, true).unwrap();
        if (thinking && c.open().unwrap().content.is_none()) || !thinking {
            assert!(r.tokens.starts_with(&prompt), "open must extend generation prompt");
        }
    }

    // Open vs closed prefix: matches when untrimmed, diverges when trailing whitespace is trimmed by closed render.
    let no_ws = ctx(json!({
        "thinking": true,
        "messages": [{"role": "user", "content": "u"}, open_msg(Some("plan"), Some("ans"))]
    }));
    let mut no_ws_closed = no_ws.clone();
    no_ws_closed.messages.last_mut().unwrap().open = false;
    assert!(
        f.render(&no_ws_closed, false)
            .unwrap()
            .tokens
            .starts_with(&f.render(&no_ws, false).unwrap().tokens)
    );

    let trailing_ws = ctx(json!({
        "thinking": false,
        "messages": [{"role": "user", "content": "u"}, open_msg(None, Some("ans "))]
    }));
    let mut trailing_ws_closed = trailing_ws.clone();
    trailing_ws_closed.messages.last_mut().unwrap().open = false;
    assert!(
        !f.render(&trailing_ws_closed, false)
            .unwrap()
            .tokens
            .starts_with(&f.render(&trailing_ws, false).unwrap().tokens)
    );

    // Control text inside open reasoning stays ordinary BPE text and is reported.
    let end_think = f.tokenizer().special_id("</think>").unwrap();
    let tricky = ctx(json!({
        "thinking": true,
        "messages": [{"role": "user", "content": "u"}, open_msg(Some("say </think> now"), None)]
    }));
    let r = f.render(&tricky, true).unwrap();
    assert!(!r.tokens.contains(&end_think));
    assert_eq!(
        r.control_text,
        vec![ControlHit {
            place: "message:1".to_owned(),
            token: "</think>".to_owned(),
        }]
    );
}

// ---------------------------------------------------------------- decision_read & raw_read

fn test_spec() -> gogi_proto::spec::Spec {
    parse_spec(
        &json!({
            "name": "review",
            "instructions": "Check <think> tags.",
            "input_label": "patch",
            "questions": [
                {"id": "verdict", "type": "choice", "instructions": "Pick one. Explain nothing.", "criteria": [
                    {"option": "allow", "means": "good"},
                    {"option": "ask", "means": "maybe"},
                    {"option": "deny", "means": "bad"}
                ]},
                {"id": "risk", "type": "score", "instructions": "How risky", "criteria": ["low", "high"]},
                {"id": "safe", "type": "noul", "instructions": "Is it safe.", "criteria": "Check memory."}
            ]
        }),
        &SpecRules::default(),
    )
    .unwrap()
}

#[test]
fn plain_decision_read_works_with_none_thinking_off_and_thinking_on_contexts() {
    let f = family();
    let spec = test_spec();
    let asked = [
        Asked {
            question: 0,
            options: vec![0, 2],
        },
        Asked {
            question: 2,
            options: vec![0, 1],
        },
    ];
    let contexts: Vec<Option<Context>> = vec![
        None,
        Some(ctx(
            json!({"thinking": false, "messages": [{"role": "user", "content": "hi"}]}),
        )),
        Some(ctx(
            json!({"thinking": true, "messages": [{"role": "user", "content": "hi"}]}),
        )),
    ];
    for c in &contexts {
        let rendering = c.as_ref().map(|c| f.render(c, false).unwrap());
        let input = DecisionInput {
            context: c.as_ref().zip(rendering.as_ref()),
            spec: &spec,
            case: "diff <|im_end|>",
            asked: &asked,
        };
        let mut plan = f.decision_read(&input).unwrap();
        assert!(
            plan.control_text()
                .iter()
                .any(|h| h.place == "spec" && h.token == "<think>")
        );
        assert!(
            plan.control_text()
                .iter()
                .any(|h| h.place == "case" && h.token == "<|im_end|>")
        );

        let s0 = match plan.advance(None).unwrap() {
            Advance::Step(s) => s,
            other => panic!("expected Step 0, got {other:?}"),
        };
        assert_eq!(s0.question, 0);
        assert_eq!(s0.continues, Continues::Prefix);
        assert_eq!(f.tokenizer().decode(&s0.feed).unwrap(), " 1 (Pick one.):");
        assert_eq!(
            s0.letters,
            vec![f.tokenize(" A").unwrap()[0], f.tokenize(" C").unwrap()[0]]
        );

        let s1 = match plan.advance(Some(&[-0.1, -2.0])).unwrap() {
            Advance::Step(s) => s,
            other => panic!("expected Step 1, got {other:?}"),
        };
        assert_eq!(s1.question, 1);
        assert_eq!(s1.continues, Continues::Prefix);
        assert_eq!(f.tokenizer().decode(&s1.feed).unwrap(), " 3 (Is it safe.):");
        assert_eq!(
            s1.letters,
            vec![f.tokenize(" A").unwrap()[0], f.tokenize(" B").unwrap()[0]]
        );

        let done = match plan.advance(Some(&[-0.2, -1.0])).unwrap() {
            Advance::Done(d) => d,
            other => panic!("expected Done, got {other:?}"),
        };
        let mut full = rendering.as_ref().map_or(Vec::new(), |r| r.tokens[..r.end].to_vec());
        full.extend(plan.prefix());
        let full_text = f.tokenizer().decode(&full).unwrap();
        assert!(full_text.ends_with("<|im_start|>assistant\n<think></think>Answer to question"));
        assert_eq!(done.rendered_hash, content_id(full_text.as_bytes()));

        // Calling advance after Done is an internal error.
        assert!(!plan.advance(None).unwrap_err().is_client());
    }
}

#[test]
fn queue_decision_read_follows_schema_order_and_feeds_chosen_letter_first() {
    let f = family();
    let spec = test_spec();
    let queue_tool = json!({
        "name": "next",
        "input_schema": {
            "type": "object",
            "properties": {
                "answers": {
                    "type": "object",
                    "properties": {
                        "risk": {"type": "string", "enum": ["A", "B"]},
                        "verdict": {"type": "string", "enum": ["A", "B", "C"]}
                    }
                }
            }
        }
    });
    let c = ctx(json!({
        "thinking": true,
        "tools": [queue_tool],
        "queue": "next",
        "messages": [
            {"role": "system", "content": "Judge."},
            {"role": "user", "content": "Start."},
            {"role": "assistant", "reasoning": "ready", "tool_calls": [{"id": "c0", "name": "next", "input": {}}]}
        ]
    }));
    let rendering = f.render(&c, false).unwrap();
    // Ask verdict (slot 0) then risk (slot 1); schema puts risk BEFORE verdict.
    let asked = [
        Asked {
            question: 0,
            options: vec![0, 1, 2],
        },
        Asked {
            question: 1,
            options: vec![0, 1],
        },
    ];
    let input = DecisionInput {
        context: Some((&c, &rendering)),
        spec: &spec,
        case: "item <think>",
        asked: &asked,
    };
    let mut plan = f.decision_read(&input).unwrap();
    // Queue read only reports control text in `case`, not `spec`.
    assert_eq!(
        plan.control_text(),
        &[ControlHit {
            place: "case".to_owned(),
            token: "<think>".to_owned(),
        }]
    );

    // Step 0 must be `risk` (asked slot 1).
    let s0 = match plan.advance(None).unwrap() {
        Advance::Step(s) => s,
        other => panic!("expected step 0, got {other:?}"),
    };
    assert_eq!(s0.question, 1);
    assert_eq!(s0.continues, Continues::PreviousStep);
    assert_eq!(f.tokenizer().decode(&s0.feed).unwrap(), "{\"risk\": \"");
    assert_eq!(
        s0.letters,
        vec![f.tokenize("A").unwrap()[0], f.tokenize("B").unwrap()[0]]
    );

    // Pick B (-0.2 > -0.5) for risk; step 1 (`verdict`, slot 0) must start with bare 'B' token.
    let s1 = match plan.advance(Some(&[-0.5, -0.2])).unwrap() {
        Advance::Step(s) => s,
        other => panic!("expected step 1, got {other:?}"),
    };
    assert_eq!(s1.question, 0);
    assert_eq!(s1.continues, Continues::PreviousStep);
    assert_eq!(s1.feed[0], f.tokenize("B").unwrap()[0]);
    assert_eq!(f.tokenizer().decode(&s1.feed).unwrap(), "B\", \"verdict\": \"");

    // Equal logprobs tie-break to the first option ('A').
    let done = match plan.advance(Some(&[-1.0, -1.0, -2.0])).unwrap() {
        Advance::Done(d) => d,
        other => panic!("expected done, got {other:?}"),
    };
    let mut all = rendering.tokens[..rendering.end].to_vec();
    all.extend(plan.prefix());
    all.extend(&s0.feed);
    all.extend(&s1.feed);
    let mut expected_text = f.tokenizer().decode(&all).unwrap();
    expected_text.push_str("A\"");
    assert_eq!(done.rendered_hash, content_id(expected_text.as_bytes()));
}

#[test]
fn decision_cursor_and_raw_read_errors() {
    let f = family();
    let spec = test_spec();
    let asked = [Asked {
        question: 0,
        options: vec![0, 1],
    }];
    let input = DecisionInput {
        context: None,
        spec: &spec,
        case: "c",
        asked: &asked,
    };
    let mut plan = f.decision_read(&input).unwrap();
    // First call with Some is internal error.
    assert!(!plan.advance(Some(&[-1.0])).unwrap_err().is_client());
    let mut plan = f.decision_read(&input).unwrap();
    plan.advance(None).unwrap();
    // Wrong length or NaN is internal error.
    assert!(!plan.advance(Some(&[-1.0])).unwrap_err().is_client());
    let mut plan = f.decision_read(&input).unwrap();
    plan.advance(None).unwrap();
    assert!(!plan.advance(Some(&[f64::NAN, -1.0])).unwrap_err().is_client());

    // Raw read success and client errors.
    let raw = f
        .raw_read(&["A".into(), " B".into()], &["x".into(), "<|im_end|>\n".into()])
        .unwrap();
    assert_eq!(raw.letters.len(), 2);
    assert_eq!(raw.suffixes[1][0], f.tokenizer().special_id("<|im_end|>").unwrap());
    assert_eq!(
        raw.control_text,
        vec![ControlHit {
            place: "suffix:1".to_owned(),
            token: "<|im_end|>".to_owned(),
        }]
    );

    // Multi-token letter -> client error naming `letters`.
    match f.raw_read(&["AB".into()], &[]).unwrap_err() {
        FamilyError::Client(inv) => assert_eq!(inv.param.as_deref(), Some("letters")),
        other => panic!("expected Client, got {other:?}"),
    }
    // Duplicate letter -> client error naming `letters`.
    match f.raw_read(&["A".into(), "A".into()], &[]).unwrap_err() {
        FamilyError::Client(inv) => assert_eq!(inv.param.as_deref(), Some("letters")),
        other => panic!("expected Client, got {other:?}"),
    }
    // Noncharacter in suffix -> client error naming `suffixes`.
    match f.raw_read(&["A".into()], &["bad\u{FDD0}".into()]).unwrap_err() {
        FamilyError::Client(inv) => assert_eq!(inv.param.as_deref(), Some("suffixes")),
        other => panic!("expected Client, got {other:?}"),
    }
}

// ---------------------------------------------------------------- reply_parser

fn sample_tools() -> Vec<Tool> {
    vec![
        serde_json::from_value(json!({
            "name": "run",
            "description": "Execute",
            "input_schema": {
                "type": "object",
                "properties": {
                    "cmd": {"type": "string"},
                    "count": {"type": "integer"},
                    "ratio": {"type": "number"},
                    "flag": {"type": "boolean"},
                    "tags": {"type": "array"},
                    "meta": {"type": "object"},
                    "either": {"anyOf": [{"type": "integer"}, {"type": "string"}]}
                },
                "required": ["cmd"]
            }
        }))
        .unwrap(),
    ]
}

#[test]
fn reply_parser_streams_phases_parses_typed_tool_calls_and_handles_stop_tokens() {
    let f = family();
    let tools = sample_tools();
    let im_end = f.tokenizer().special_id("<|im_end|>").unwrap();
    let eot = f.tokenizer().special_id("<|endoftext|>").unwrap();

    let reply_text = concat!(
        "  step 1 </think>\nHello!\n",
        "<tool_call>\n<function=run>\n",
        "<parameter=count>\n42\n</parameter>\n",
        "<parameter=cmd>\nls -la\n</parameter>\n",
        "<parameter=ratio>\n1.5\n</parameter>\n",
        "<parameter=flag>\ntrue\n</parameter>\n",
        "<parameter=tags>\n[\"a\", \"b\"]\n</parameter>\n",
        "<parameter=meta>\n{\"k\": 1}\n</parameter>\n",
        "<parameter=either>\nhello\n</parameter>\n",
        "</function>\n</tool_call>"
    );
    let ids = f.tokenize_special(reply_text).unwrap();

    let mut parser = f.reply_parser(ReplyStart::prompt(true), &tools).unwrap();
    assert_eq!(parser.phase(), Phase::Reasoning);
    let mut streamed_reasoning = String::new();
    let mut streamed_content = String::new();
    let mut saw_call = false;
    for id in ids {
        let step = parser.push(id).unwrap();
        match step.phase {
            Phase::Reasoning => streamed_reasoning.push_str(&step.piece),
            Phase::Content => streamed_content.push_str(&step.piece),
            Phase::Call => saw_call = true,
            Phase::Unknown => panic!("unexpected Phase::Unknown"),
        }
    }
    assert_eq!(parser.phase(), Phase::Call);
    assert!(saw_call);
    assert_eq!(streamed_reasoning, "  step 1 ");
    assert_eq!(streamed_content, "\nHello!\n");
    assert!(!parser.ended());

    // Stop token adds no text and ends the reply.
    let stop_step = parser.push(im_end).unwrap();
    assert_eq!(
        stop_step,
        ReplyStep {
            phase: Phase::Call,
            piece: String::new()
        }
    );
    assert!(parser.ended());
    // Push after stop is an internal error.
    assert!(!parser.push(0).unwrap_err().is_client());

    let parsed = parser.finish(false);
    assert!(parsed.ended);
    assert_eq!(parsed.reasoning, "step 1");
    assert_eq!(parsed.content, "Hello!");
    assert_eq!(parsed.calls.len(), 1);
    match &parsed.calls[0] {
        ReplyCall::Parsed { name, input } => {
            assert_eq!(name, "run");
            // Preserves key order as written by the model (`count` before `cmd`).
            let keys: Vec<&str> = input.keys().map(String::as_str).collect();
            assert_eq!(keys, vec!["count", "cmd", "ratio", "flag", "tags", "meta", "either"]);
            assert_eq!(input["count"], json!(42));
            assert_eq!(input["cmd"], json!("ls -la"));
            assert_eq!(input["ratio"], json!(1.5));
            assert_eq!(input["flag"], json!(true));
            assert_eq!(input["tags"], json!(["a", "b"]));
            assert_eq!(input["meta"], json!({"k": 1}));
            assert_eq!(input["either"], json!("hello"));
        }
        other => panic!("expected Parsed call, got {other:?}"),
    }

    // <|endoftext|> is also a stop token, and out-of-range id is an internal error.
    let mut p2 = f.reply_parser(ReplyStart::prompt(false), &[]).unwrap();
    assert!(!p2.push(f.vocab_size() as u32).unwrap_err().is_client());
    for id in f.tokenize("hi").unwrap() {
        p2.push(id).unwrap();
    }
    p2.push(eot).unwrap();
    assert!(p2.ended());
    let r2 = p2.finish(false);
    assert!(r2.ended);
    assert_eq!(r2.content, "hi");
}

#[test]
fn reply_parser_preserves_open_and_max_tokens_whitespace_and_handles_utf8_and_tail() {
    let f = family();

    // Open continuation + max_tokens keeps BOTH leading and trailing whitespace.
    let mut p = f
        .reply_parser(
            ReplyStart {
                thinking: false,
                open: true,
            },
            &[],
        )
        .unwrap();
    for id in f.tokenize("  keep both  ").unwrap() {
        p.push(id).unwrap();
    }
    let r = p.finish(true);
    assert!(!r.ended);
    assert_eq!(r.content, "  keep both  ");

    // Non-open + max_tokens trims start, keeps end.
    let mut p = f.reply_parser(ReplyStart::prompt(false), &[]).unwrap();
    for id in f.tokenize("  keep end  ").unwrap() {
        p.push(id).unwrap();
    }
    assert_eq!(p.finish(true).content, "keep end  ");

    // Held-back partial marker ("</thi") flushes into `tail`.
    let mut p = f.reply_parser(ReplyStart::prompt(true), &[]).unwrap();
    for id in f.tokenize("thought</thi").unwrap() {
        p.push(id).unwrap();
    }
    let r = p.finish(true);
    assert_eq!(r.reasoning, "thought</thi");
    assert_eq!(
        r.tail,
        vec![ReplyStep {
            phase: Phase::Reasoning,
            piece: "</thi".to_owned(),
        }]
    );

    // Multi-byte UTF-8 ("🎉") split across 4 single-byte tokens emits on the 4th byte.
    let mut p = f.reply_parser(ReplyStart::prompt(false), &[]).unwrap();
    let emoji_bytes = "🎉".as_bytes();
    assert_eq!(emoji_bytes.len(), 4);
    for &b in &emoji_bytes[..3] {
        assert_eq!(p.push(u32::from(b)).unwrap().piece, "");
    }
    assert_eq!(p.push(u32::from(emoji_bytes[3])).unwrap().piece, "🎉");
    // Incomplete trailing UTF-8 byte becomes U+FFFD in tail on finish.
    assert_eq!(p.push(u32::from(emoji_bytes[0])).unwrap().piece, "");
    let r = p.finish(false);
    assert_eq!(r.content, "🎉\u{fffd}");
    assert_eq!(
        r.tail,
        vec![ReplyStep {
            phase: Phase::Content,
            piece: "\u{fffd}".to_owned(),
        }]
    );
}

#[test]
fn reply_parser_reports_malformed_calls_and_rejects_bad_tool_schemas() {
    let f = family();
    let tools = sample_tools();

    // Missing required parameter `cmd` -> Malformed.
    let bad_call = "<tool_call>\n<function=run>\n<parameter=count>\n5\n</parameter>\n</function>\n</tool_call>";
    let mut p = f.reply_parser(ReplyStart::prompt(false), &tools).unwrap();
    for id in f.tokenize_special(bad_call).unwrap() {
        p.push(id).unwrap();
    }
    let r = p.finish(false);
    assert_eq!(r.calls.len(), 1);
    assert!(matches!(&r.calls[0], ReplyCall::Malformed { error, .. } if error.contains("missing required")));

    // Without tools, `<tool_call>` is plain content text.
    let mut p = f.reply_parser(ReplyStart::prompt(false), &[]).unwrap();
    for id in f.tokenize_special(bad_call).unwrap() {
        p.push(id).unwrap();
    }
    let r = p.finish(false);
    assert!(r.calls.is_empty());
    assert_eq!(r.content, bad_call);

    // Invalid tool schema type -> Client error.
    let bad_tool: Tool = serde_json::from_value(json!({
        "name": "bad",
        "input_schema": {"type": "object", "properties": {"x": {"type": "bogus"}}}
    }))
    .unwrap();
    assert!(
        f.reply_parser(ReplyStart::prompt(false), &[bad_tool])
            .err()
            .expect("bad tool schema must fail")
            .is_client()
    );
}

// ---------------------------------------------------------------- extensions

#[test]
fn tokenize_detokenize_and_pieces_match_contract() {
    let f = family();
    let im_end = f.tokenizer().special_id("<|im_end|>").unwrap();

    // tokenize keeps control text as ordinary BPE tokens; tokenize_special yields the special token id.
    let plain = f.tokenize("<|im_end|>").unwrap();
    assert!(!plain.contains(&im_end));
    assert_eq!(f.detokenize(&plain).unwrap(), "<|im_end|>");
    assert_eq!(f.tokenize_special("<|im_end|>").unwrap(), vec![im_end]);
    assert_eq!(f.pieces(&[im_end]).unwrap(), vec!["<|im_end|>"]);

    // Noncharacter refused by both tokenize and tokenize_special.
    assert!(f.tokenize("a\u{FFFF}").unwrap_err().is_client());
    assert!(f.tokenize_special("a\u{FFFF}").unwrap_err().is_client());

    // Invalid UTF-8 byte sequence refused by detokenize with param "tokens", lossy in pieces.
    let bad_utf8 = vec![u32::from(b'\xF0'), u32::from(b'\x9F')];
    match f.detokenize(&bad_utf8).unwrap_err() {
        FamilyError::Client(inv) => assert_eq!(inv.param.as_deref(), Some("tokens")),
        other => panic!("expected Client(tokens), got {other:?}"),
    }
    assert_eq!(f.pieces(&bad_utf8).unwrap(), vec!["\u{fffd}", "\u{fffd}"]);

    // Out-of-vocab id refused by detokenize and pieces with param "tokens".
    let oob = vec![f.vocab_size() as u32];
    match f.detokenize(&oob).unwrap_err() {
        FamilyError::Client(inv) => assert_eq!(inv.param.as_deref(), Some("tokens")),
        other => panic!("expected Client(tokens), got {other:?}"),
    }
    match f.pieces(&oob).unwrap_err() {
        FamilyError::Client(inv) => assert_eq!(inv.param.as_deref(), Some("tokens")),
        other => panic!("expected Client(tokens), got {other:?}"),
    }
}

#[test]
fn latent_record_uses_endoftext_placeholder_and_kind_5_layout() {
    let f = family();
    let eot = f.tokenizer().special_id("<|endoftext|>").unwrap();
    let (pad, rec) = f.latent_record(17, 2, 2048).expect("Qwen4 family gives latent records");
    assert_eq!(pad, eot);
    assert_eq!(rec.len(), 32);
    assert_eq!(u32::from_le_bytes(rec[0..4].try_into().unwrap()), 5);
    assert_eq!(u32::from_le_bytes(rec[4..8].try_into().unwrap()), 2);
    assert_eq!(u64::from_le_bytes(rec[8..16].try_into().unwrap()), 17);
    assert_eq!(u32::from_le_bytes(rec[16..20].try_into().unwrap()), 2048);
    assert_eq!(&rec[20..32], &[0u8; 12]);
}

#[test]
fn render_image_object_part_expands_image_pad_and_builds_media_rows() {
    struct OneObject {
        id: String,
        bytes: Vec<u8>,
    }
    impl Objects for OneObject {
        fn bytes(&self, id: &str) -> Option<Vec<u8>> {
            (id == self.id).then(|| self.bytes.clone())
        }
    }

    let tok = vision_tokenizer();

    // Build a minimal 64x64 RGB PNG (resizes up to 256x256 = 64 image tokens).
    let mut png_bytes = Vec::new();
    {
        let mut enc = png::Encoder::new(&mut png_bytes, 64, 64);
        enc.set_color(png::ColorType::Rgb);
        enc.set_depth(png::BitDepth::Eight);
        let mut writer = enc.write_header().expect("png header");
        writer.write_image_data(&vec![128u8; 64 * 64 * 3]).expect("png data");
    }
    let obj_id = "blake3:0000000000000000000000000000000000000000000000000000000000000001".to_owned();
    let f = Qwen4Family::new(tok).expect("family").with_objects(Arc::new(OneObject {
        id: obj_id.clone(),
        bytes: png_bytes,
    }));

    let c = ctx(json!({
        "thinking": false,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "object", "id": obj_id, "mime": "image/png"},
                {"type": "text", "text": "What color? <|im_end|>"}
            ]
        }]
    }));
    let rendered = f.render(&c, true).expect("render image context must succeed");
    let img_pad = f.tokenizer().special_id("<|image_pad|>").unwrap();
    assert_eq!(rendered.tokens.iter().filter(|&&t| t == img_pad).count(), 64);
    assert_eq!(rendered.media.len(), 1);
    assert_eq!(rendered.media[0].count, 64);
    assert_eq!(rendered.control_text.len(), 1);
    assert_eq!(rendered.control_text[0].token, "<|im_end|>");

    let rows = f.media_rows(&rendered).expect("media_rows encodes kind-1 record");
    assert_eq!(rows.len(), 1);
    let rec = &rows[0].meta;
    assert_eq!(u32::from_le_bytes(rec[0..4].try_into().unwrap()), 1);
    assert_eq!(u32::from_le_bytes(rec[4..8].try_into().unwrap()), 64);
    assert_eq!(u32::from_le_bytes(rec[20..24].try_into().unwrap()), 16); // 256 / 16
    assert_eq!(u32::from_le_bytes(rec[24..28].try_into().unwrap()), 16); // 256 / 16
    assert_eq!(rows[0].rows.len(), 256 * 1536 * 4);

    // Noncharacter inside a text part beside an image object part must still be refused by message_strings.
    let bad = ctx(json!({
        "thinking": false,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "object", "id": obj_id, "mime": "image/png"},
                {"type": "text", "text": "bad\u{FFFF}text"}
            ]
        }]
    }));
    assert!(f.render(&bad, true).unwrap_err().is_client());
}
