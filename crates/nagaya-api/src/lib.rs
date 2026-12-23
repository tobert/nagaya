//! The Nagaya API contract as code, with no I/O.
//!
//! `docs/spec.md` is the contract; this crate is what a client or a server needs to speak it:
//! - OpenAI-compatible wire types for chat, models, embeddings, images, and speech (`openai`);
//! - `/v1/nagaya/*` extension wire types (`ext`);
//! - wire types for every context, decision, read, generation, embedding, object, and control
//!   request and response (`context`, `pins`, `objects`, `reads`, `generation`, `decision`,
//!   `embeddings`, `control`, `layer_loop`, `cycles`, `identity`, `error`);
//! - the rules a request must meet (`message::validate`, `Context::check`, `spec::parse_spec`);
//! - what a server checks of an open message, the seams of a continuation (`continuation`);
//! - canonical JSON, content ids, and `spec_id` (`canon`);
//! - context records: the context id, a `parent`, and the reply in a record (`record`);
//! - the pooling math in `f64` and the check that a decision's numbers obey it
//!   (`math::pool`, `math::verify`).

pub mod canon;
pub mod context;
pub mod continuation;
pub mod control;
pub mod cycles;
pub mod decision;
pub mod embeddings;
pub mod error;
pub mod ext;
pub mod generation;
pub mod identity;
pub mod ids;
pub mod layer_loop;
pub mod math;
pub mod message;
pub mod objects;
pub mod openai;
pub mod pins;
pub mod reads;
pub mod record;
pub mod replies;
pub mod spec;

pub use canon::{canonical_json, content_id, spec_id_of};
pub use context::{Context, ContextBuild, ContextBuilt, MediaCount, MediaUsage, SnapshotInfo, Tier, Tool, Usage};
pub use error::{ErrorBody, ErrorDetail, ErrorType, Invalid};
pub use ids::{ContentId, ContextId, SnapshotId, SpecId, content_id_problem};
pub use message::{Content, Message, Part, Role, ToolCall};
pub use record::{Unresolved, context_id, record_text, resolve, resolve_request, with_reply};

/// Accepts `null` or a value but, unlike a plain `Option`, requires the member.
pub(crate) fn required_nullable<'de, D, T>(de: D) -> Result<Option<T>, D::Error>
where
    D: serde::Deserializer<'de>,
    T: serde::Deserialize<'de>,
{
    <Option<T> as serde::Deserialize>::deserialize(de)
}

pub(crate) fn is_false(b: &bool) -> bool {
    !*b
}
