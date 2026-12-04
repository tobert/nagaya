//! The text rules of the Qwen4 family (spec 11.3, docs/engine-abi.md "Qwen4"):
//! the `tiktoken.model` byte-level BPE tokenizer, segment-based chat encoder (`encoding_qwen4.py`),
//! and control-token response parser.

pub mod encoding;
mod error;
pub mod tokenizer;

pub use encoding::{
    EncodeOptions, EncodeSegment, ParsedAssistantResponse, ParsedToolCall, Qwen4ChatEncoder, ReasoningEffort,
    parse_assistant_response_ids,
};
pub use error::Error;
pub use tokenizer::{BASE_TOKENS, RESERVED_SPECIAL_TOKENS, Tokenizer, VOCAB_SIZE, pretokenize};
