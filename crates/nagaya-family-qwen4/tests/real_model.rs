//! Real-model tokenizer and chat-encoder checks gated on `QWEN4_MODEL_DIR`.
//! Skips cleanly with one stderr line when the env var is absent (docs/new-engine.md).

use std::path::PathBuf;

use nagaya_family_qwen4::{EncodeOptions, Qwen4ChatEncoder, ReasoningEffort, Tokenizer, VOCAB_SIZE};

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
fn real_model_matches_readme_tokenizer_example() {
    let Some(dir) = model_dir() else { return };
    let tok = Tokenizer::from_dir(&dir).expect("load real Qwen4 tiktoken.model");
    assert_eq!(tok.len(), VOCAB_SIZE);

    // Exact example from Qwen4-35B-A3B-FP8 README-tokenizer.md lines 28-86.
    let messages = vec![serde_json::json!({
        "role": "user",
        "content": "Write a Python function to merge two sorted linked lists. <think>",
    })];
    let ids = Qwen4ChatEncoder::render_tokens(
        &tok,
        &messages,
        None,
        EncodeOptions {
            add_generation_prompt: true,
            enable_thinking: None,
            reasoning_effort: Some(ReasoningEffort::High),
            preserve_thinking: true,
        },
    )
    .expect("render README example");

    let expected: Vec<u32> = vec![
        248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 1496, 13, 248046, 198, 248045, 846, 198, 7734, 264, 12654,
        709, 310, 10562, 1330, 10300, 10278, 11140, 13, 361, 26003, 29, 248046, 198, 248045, 74455, 198, 248068,
    ];
    assert_eq!(ids, expected);
}
