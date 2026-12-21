//! Real-model council tests for [`Qwen4Family`] gated on `QWEN4_MODEL_DIR`.
//! Skips cleanly with one stderr line when unset; panics when `NAGAYA_REQUIRE_MODELS=1` (docs/new-engine.md).

use std::path::PathBuf;
use std::sync::OnceLock;

use gogi_proto::context::{Context, Tool};
use gogi_proto::generation::Phase;
use gogi_proto::spec::{SpecRules, parse_spec};
use nagaya_council::family::{Advance, Asked, Continues, DecisionInput, Family, ReplyCall, ReplyStart};
use nagaya_family_qwen4::{Qwen4Family, VOCAB_SIZE};
use serde_json::{Value, json};

fn model_dir() -> Option<PathBuf> {
    match std::env::var_os("QWEN4_MODEL_DIR") {
        Some(v) if !v.is_empty() => Some(PathBuf::from(v)),
        _ => {
            if std::env::var_os("NAGAYA_REQUIRE_MODELS").is_some() {
                panic!("NAGAYA_REQUIRE_MODELS is set, but QWEN4_MODEL_DIR is unset");
            }
            eprintln!("skip: QWEN4_MODEL_DIR is unset");
            None
        }
    }
}

fn family() -> Option<&'static Qwen4Family> {
    static F: OnceLock<Option<Qwen4Family>> = OnceLock::new();
    F.get_or_init(|| {
        let dir = model_dir()?;
        Some(Qwen4Family::from_dir(&dir).expect("load Qwen4Family from QWEN4_MODEL_DIR"))
    })
    .as_ref()
}

fn ctx(v: Value) -> Context {
    serde_json::from_value(v).expect("valid test context")
}

#[test]
fn real_model_family_identity_and_template_id() {
    let Some(f) = family() else { return };
    assert_eq!(f.vocab_size(), VOCAB_SIZE);
    assert!(f.thinks());
    assert_eq!(f.letter_count(), 26);
    assert!(f.tokenizer_hash().starts_with("sha256:"));
    assert_eq!(f.tokenizer_hash().len(), "sha256:".len() + 64);

    let (council, chat) = f.template_id().split_once('+').expect("two-part template_id");
    assert!(council.starts_with("nagaya-council:"), "{}", f.template_id());
    assert_eq!(council.len(), "nagaya-council:".len() + 16);
    assert!(chat.starts_with("qwen4-chat:"), "{}", f.template_id());
    assert_eq!(chat.len(), "qwen4-chat:".len() + 16);

    // Deterministic across reloads.
    let dir = model_dir().unwrap();
    let f2 = Qwen4Family::from_dir(&dir).expect("reload Qwen4Family");
    assert_eq!(f.template_id(), f2.template_id());
    assert_eq!(f.tokenizer_hash(), f2.tokenizer_hash());
}

#[test]
fn real_model_render_matches_readme_example_and_open_continuations() {
    let Some(f) = family() else { return };

    // Matches Qwen4-35B-A3B-FP8 README-tokenizer.md example bit-for-bit.
    let c = ctx(json!({
        "thinking": true,
        "messages": [
            {"role": "user", "content": "Write a Python function to merge two sorted linked lists. <think>"}
        ]
    }));
    let r = f.render(&c, true).unwrap();
    let expected: Vec<u32> = vec![
        248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 1496, 13, 248046, 198, 248045, 846, 198, 7734, 264, 12654,
        709, 310, 10562, 1330, 10300, 10278, 11140, 13, 361, 26003, 29, 248046, 198, 248045, 74455, 198, 248068,
    ];
    assert_eq!(r.tokens, expected);
    assert_eq!(r.control_text.len(), 1);
    assert_eq!(r.control_text[0].place, "message:0");
    assert_eq!(r.control_text[0].token, "<think>");

    // Open continuation extends the generation prompt on the real tokenizer.
    let open = ctx(json!({
        "thinking": true,
        "messages": [
            {"role": "user", "content": "Write a Python function to merge two sorted linked lists. <think>", "snap": true},
            {"role": "assistant", "continue": true, "reasoning": "We need two pointers "}
        ]
    }));
    let r_open = f.render(&open, true).unwrap();
    assert!(r_open.tokens.starts_with(&r.tokens));
    assert_eq!(r_open.end, r_open.tokens.len());
    assert!(
        f.detokenize(&r_open.tokens)
            .unwrap()
            .ends_with("<think>We need two pointers ")
    );
}

#[test]
fn real_model_decisions_raw_read_and_reply_parser() {
    let Some(f) = family() else { return };

    let spec = parse_spec(
        &json!({
            "name": "gate",
            "instructions": "Review the command.",
            "input_label": "command",
            "questions": [
                {"id": "verdict", "type": "choice", "instructions": "Allow it. Pick one.", "criteria": [
                    {"option": "allow", "means": "safe"},
                    {"option": "deny", "means": "unsafe"}
                ]},
                {"id": "undo", "type": "score", "instructions": "Reversibility", "criteria": ["easy", "hard"]}
            ]
        }),
        &SpecRules::default(),
    )
    .unwrap();
    let asked = [
        Asked {
            question: 0,
            options: vec![0, 1],
        },
        Asked {
            question: 1,
            options: vec![0, 1],
        },
    ];

    // Plain decision read with thinking: true context.
    let c = ctx(json!({"thinking": true, "messages": [{"role": "user", "content": "Check this."}]}));
    let rend = f.render(&c, false).unwrap();
    let mut plan = f
        .decision_read(&DecisionInput {
            context: Some((&c, &rend)),
            spec: &spec,
            case: "rm -rf /tmp/scratch",
            asked: &asked,
        })
        .unwrap();
    let s0 = match plan.advance(None).unwrap() {
        Advance::Step(s) => s,
        other => panic!("expected Step, got {other:?}"),
    };
    assert_eq!(s0.continues, Continues::Prefix);
    assert_eq!(s0.letters.len(), 2);
    let s1 = match plan.advance(Some(&[-0.1, -2.0])).unwrap() {
        Advance::Step(s) => s,
        other => panic!("expected Step, got {other:?}"),
    };
    assert_eq!(s1.continues, Continues::Prefix);
    assert!(matches!(plan.advance(Some(&[-0.2, -1.0])).unwrap(), Advance::Done(_)));

    // Queue decision read with thinking: true context.
    let q_tool = json!({
        "name": "next",
        "input_schema": {
            "type": "object",
            "properties": {
                "answers": {
                    "type": "object",
                    "properties": {
                        "undo": {"type": "string", "enum": ["A", "B"]},
                        "verdict": {"type": "string", "enum": ["A", "B"]}
                    }
                }
            }
        }
    });
    let qc = ctx(json!({
        "thinking": true,
        "tools": [q_tool],
        "queue": "next",
        "messages": [
            {"role": "system", "content": "Judge."},
            {"role": "user", "content": "Go."},
            {"role": "assistant", "reasoning": "ok", "tool_calls": [{"id": "c0", "name": "next", "input": {}}]}
        ]
    }));
    let qrend = f.render(&qc, false).unwrap();
    let mut qplan = f
        .decision_read(&DecisionInput {
            context: Some((&qc, &qrend)),
            spec: &spec,
            case: "ls",
            asked: &asked,
        })
        .unwrap();
    let qs0 = match qplan.advance(None).unwrap() {
        Advance::Step(s) => s,
        other => panic!("expected Step, got {other:?}"),
    };
    assert_eq!(qs0.question, 1); // undo comes first in schema
    let qs1 = match qplan.advance(Some(&[-0.1, -2.0])).unwrap() {
        Advance::Step(s) => s,
        other => panic!("expected Step, got {other:?}"),
    };
    assert_eq!(qs1.question, 0);
    assert_eq!(qs1.feed[0], f.tokenize("A").unwrap()[0]);
    assert!(matches!(qplan.advance(Some(&[-0.3, -0.1])).unwrap(), Advance::Done(_)));

    // Real-model reply parser with real special token ids (</think>=248069, <tool_call>=248058,
    // </tool_call>=248059, <|im_end|>=248046).
    let tool: Tool = serde_json::from_value(json!({
        "name": "echo",
        "input_schema": {
            "type": "object",
            "properties": {"msg": {"type": "string"}, "n": {"type": "integer"}},
            "required": ["msg"]
        }
    }))
    .unwrap();
    let mut ids = f.tokenize("thinking...").unwrap();
    ids.push(248069); // </think>
    ids.extend(f.tokenize("Calling tool.").unwrap());
    ids.push(248058); // <tool_call>
    ids.extend(
        f.tokenize(
            "\n<function=echo>\n<parameter=msg>\nhi\n</parameter>\n<parameter=n>\n7\n</parameter>\n</function>\n",
        )
        .unwrap(),
    );
    ids.push(248059); // </tool_call>
    ids.push(248046); // <|im_end|>

    let mut parser = f.reply_parser(ReplyStart::prompt(true), &[tool]).unwrap();
    assert_eq!(parser.phase(), Phase::Reasoning);
    for id in ids {
        parser.push(id).unwrap();
    }
    assert!(parser.ended());
    let parsed = parser.finish(false);
    assert!(parsed.ended);
    assert_eq!(parsed.reasoning, "thinking...");
    assert_eq!(parsed.content, "Calling tool.");
    assert_eq!(parsed.calls.len(), 1);
    match &parsed.calls[0] {
        ReplyCall::Parsed { name, input } => {
            assert_eq!(name, "echo");
            assert_eq!(input["msg"], json!("hi"));
            assert_eq!(input["n"], json!(7));
        }
        other => panic!("expected Parsed call, got {other:?}"),
    }
}
