//! Fixture tests comparing `nagaya-family-qwen4` bit-for-bit against Qwen4's Python reference
//! (`tools/qwen4_family_fixture.py`: `ids.json`, `chat.json`, `reply.json`).

use std::path::{Path, PathBuf};

use nagaya_family_qwen4::{EncodeOptions, Qwen4ChatEncoder, ReasoningEffort, Tokenizer, parse_assistant_response_ids};
use serde_json::Value;

fn fixtures_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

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

#[test]
fn fixtures_stay_under_one_megabyte() {
    let dir = fixtures_dir();
    let mut total = 0u64;
    for entry in std::fs::read_dir(&dir).expect("read tests/fixtures") {
        let entry = entry.unwrap();
        if entry.file_type().unwrap().is_file() {
            total += entry.metadata().unwrap().len();
        }
    }
    assert!(total > 0, "fixtures directory must not be empty");
    assert!(
        total < 1 << 20,
        "fixtures total {total} bytes exceeds 1 MiB convention (docs/new-engine.md)"
    );
}

fn parse_effort(val: Option<&Value>) -> Option<ReasoningEffort> {
    match val.and_then(Value::as_str) {
        Some("off") => Some(ReasoningEffort::Off),
        Some("low") => Some(ReasoningEffort::Low),
        Some("high") => Some(ReasoningEffort::High),
        Some("xhigh") => Some(ReasoningEffort::XHigh),
        Some(other) => panic!("unexpected effort in fixture: {other}"),
        None => None,
    }
}

#[test]
fn chat_encoder_text_matches_reference_fixture_without_model() {
    let raw = std::fs::read(fixtures_dir().join("chat.json")).expect("read chat.json");
    let doc: Value = serde_json::from_slice(&raw).expect("parse chat.json");
    let cases = doc["cases"].as_array().expect("cases array");
    assert!(!cases.is_empty());

    for case in cases {
        let name = case["name"].as_str().unwrap();
        let messages = case["messages"].as_array().unwrap();
        let tools = case["tools"].as_array().map(|a| a.as_slice());
        let opts_obj = case["options"].as_object().unwrap();
        let options = EncodeOptions {
            add_generation_prompt: opts_obj
                .get("add_generation_prompt")
                .and_then(Value::as_bool)
                .unwrap_or(false),
            enable_thinking: opts_obj.get("enable_thinking").and_then(Value::as_bool),
            reasoning_effort: parse_effort(opts_obj.get("reasoning_effort")),
            preserve_thinking: opts_obj
                .get("preserve_thinking")
                .and_then(Value::as_bool)
                .unwrap_or(true),
        };
        let res = Qwen4ChatEncoder::encode(messages, tools, options);
        if let Some(want_err) = case.get("error").and_then(Value::as_str) {
            assert!(res.is_err(), "case {name:?}: expected error (ref: {want_err}), got Ok");
        } else {
            let segs = res.unwrap_or_else(|e| panic!("case {name:?}: unexpected error {e}"));
            let got_text: String = segs.iter().map(|s| s.text.as_str()).collect();
            let want_text = case["text"].as_str().unwrap();
            assert_eq!(got_text, want_text, "case {name:?}: rendered text mismatch");
        }
    }
}

#[test]
fn tokenizer_chat_and_reply_match_reference_fixtures_on_real_model() {
    let Some(dir) = model_dir() else { return };
    let tok = Tokenizer::from_dir(&dir).expect("load real Qwen4 tokenizer");

    // 1. ids.json
    let ids_doc: Value = serde_json::from_slice(&std::fs::read(fixtures_dir().join("ids.json")).unwrap()).unwrap();
    let want_sha = ids_doc["meta"]["tiktoken_sha256"].as_str().unwrap();
    assert_eq!(tok.hash(), format!("sha256:{want_sha}"));
    for case in ids_doc["cases"].as_array().unwrap() {
        let text = case["text"].as_str().unwrap();
        let want_sp: Vec<u32> = case["special_ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u32)
            .collect();
        let want_plain: Vec<u32> = case["plain_ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u32)
            .collect();
        assert_eq!(
            tok.tokenize_segment(text, true).unwrap(),
            want_sp,
            "allow_special=true mismatch for {text:?}"
        );
        assert_eq!(
            tok.tokenize_segment(text, false).unwrap(),
            want_plain,
            "allow_special=false mismatch for {text:?}"
        );
        assert_eq!(tok.decode(&want_sp).unwrap(), case["decoded_special"].as_str().unwrap());
        assert_eq!(
            tok.decode(&want_plain).unwrap(),
            case["decoded_plain"].as_str().unwrap()
        );
    }

    // 2. chat.json (token IDs)
    let chat_doc: Value = serde_json::from_slice(&std::fs::read(fixtures_dir().join("chat.json")).unwrap()).unwrap();
    for case in chat_doc["cases"].as_array().unwrap() {
        if case.get("error").is_some() {
            continue;
        }
        let name = case["name"].as_str().unwrap();
        let messages = case["messages"].as_array().unwrap();
        let tools = case["tools"].as_array().map(|a| a.as_slice());
        let opts_obj = case["options"].as_object().unwrap();
        let options = EncodeOptions {
            add_generation_prompt: opts_obj
                .get("add_generation_prompt")
                .and_then(Value::as_bool)
                .unwrap_or(false),
            enable_thinking: opts_obj.get("enable_thinking").and_then(Value::as_bool),
            reasoning_effort: parse_effort(opts_obj.get("reasoning_effort")),
            preserve_thinking: opts_obj
                .get("preserve_thinking")
                .and_then(Value::as_bool)
                .unwrap_or(true),
        };
        let got_ids = Qwen4ChatEncoder::render_tokens(&tok, messages, tools, options)
            .unwrap_or_else(|e| panic!("case {name:?}: {e}"));
        let want_ids: Vec<u32> = case["ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u32)
            .collect();
        assert_eq!(got_ids, want_ids, "case {name:?}: token ids mismatch");
    }

    // 3. reply.json
    let reply_doc: Value = serde_json::from_slice(&std::fs::read(fixtures_dir().join("reply.json")).unwrap()).unwrap();
    for case in reply_doc["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let ids: Vec<u32> = case["ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u32)
            .collect();
        let res = parse_assistant_response_ids(&ids, &tok);
        if case.get("error").is_some() {
            assert!(res.is_err(), "reply case {name:?}: expected error, got {res:?}");
        } else {
            let parsed = res.unwrap_or_else(|e| panic!("reply case {name:?}: {e}"));
            let want = &case["parsed"];
            assert_eq!(
                parsed.reasoning_content.as_deref(),
                want["reasoning_content"].as_str(),
                "reply case {name:?}: reasoning_content mismatch"
            );
            assert_eq!(
                parsed.content.as_deref(),
                want["content"].as_str(),
                "reply case {name:?}: content mismatch"
            );
            let want_calls = want["tool_calls"].as_array().unwrap();
            assert_eq!(
                parsed.tool_calls.len(),
                want_calls.len(),
                "reply case {name:?}: tool_calls len"
            );
            for (got_c, want_c) in parsed.tool_calls.iter().zip(want_calls) {
                assert_eq!(got_c.name, want_c["name"].as_str().unwrap());
                assert_eq!(Value::Object(got_c.arguments.clone()), want_c["arguments"]);
            }
        }
    }
}
