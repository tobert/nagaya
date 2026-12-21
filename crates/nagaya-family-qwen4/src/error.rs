//! Errors of the Qwen4 family library.

use std::fmt;

/// An error returned while loading or running the Qwen4 tokenizer, chat encoder, or reply parser.
#[derive(Debug)]
pub enum Error {
    Io { path: String, source: std::io::Error },
    Tokenizer(String),
    TokenId { id: u32, count: usize },
    Reserved { ch: char, offset: usize },
    Bytes(String),
    Encoding(String),
    Tools(String),
    Parse(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io { path, source } => write!(
                f,
                "cannot read Qwen4 family file {path}: {source}. Check that the model directory is complete."
            ),
            Self::Tokenizer(msg) => write!(f, "Qwen4 tokenizer error: {msg}"),
            Self::TokenId { id, count } => write!(
                f,
                "token id {id} is out of range for a vocabulary of {count} tokens. Pass ids below {count}."
            ),
            Self::Reserved { ch, offset } => write!(
                f,
                "input contains reserved Unicode noncharacter U+{:04X} at character offset {offset}; remove noncharacters from client text.",
                *ch as u32
            ),
            Self::Bytes(msg) => write!(f, "Qwen4 byte decoding error: {msg}"),
            Self::Encoding(msg) => write!(f, "Qwen4 chat encoding error: {msg}"),
            Self::Tools(msg) => write!(f, "Qwen4 tool schema error: {msg}"),
            Self::Parse(msg) => write!(f, "Qwen4 reply parse error: {msg}"),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io { source, .. } => Some(source),
            _ => None,
        }
    }
}
