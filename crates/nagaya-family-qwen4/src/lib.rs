//! The text rules of the Qwen4 family (spec 11.3, docs/engine-abi.md "Qwen4"):
//! the `tiktoken.model` byte-level BPE tokenizer, segment-based chat encoder (`encoding_qwen4.py`),
//! streaming reply parser, and council [`Qwen4Family`] implementation.

pub mod council;
pub mod detok;
pub mod encoding;
mod error;
pub mod media;
pub mod processor;
pub mod reply;
pub mod tokenizer;

pub use council::{ImagePart, Objects, Qwen4Family};
pub use encoding::{
    EncodeOptions, EncodeSegment, ParsedAssistantResponse, ParsedToolCall, Qwen4ChatEncoder, ReasoningEffort,
    parse_assistant_response_ids,
};
pub use error::Error;
pub use tokenizer::{BASE_TOKENS, RESERVED_SPECIAL_TOKENS, Tokenizer, VOCAB_SIZE, pretokenize};
