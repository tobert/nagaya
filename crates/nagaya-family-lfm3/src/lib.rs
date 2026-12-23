//! The text rules of the LFM3 family (spec 11.3, 11.11): the tokenizer, the chat template, the escapes, model
//! rendering, the media positions, the media preprocessing and the reply parser of `LFM3-Omni-2B` and `LFM3-1.7B`.
//!
//! One library serves both models. It reads `tokenizer.json`, `chat_template.jinja`, `generation_config.json` and
//! `config.json` of the model folder. The tests compare each result with fixed outputs of Hugging Face's Python
//! (`tools/lfm3_family_fixture.py`).

pub mod call;
pub mod chat;
mod error;
pub mod media;
pub mod model;
pub mod tokenizer;

pub use error::Error;
pub use model::{
    EphemeralMediaGuard, Files, Kind, Lfm3Family, MediaInput, MediaKind, MediaPart, MediaRendering, MediaSpan, Mode,
    Objects, Prepared,
};
pub use tokenizer::Tokenizer;
