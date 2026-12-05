//! The Qwen4 family library for the council (spec 11.3, 11.3a, docs/engine-abi.md "Qwen4").
//!
//! Contexts render through [`Qwen4ChatEncoder`] using segment-level `allow_special` anti-injection encoding:
//! - `context.thinking == false` maps to [`ReasoningEffort::Off`] (`"Reasoning effort is set to off."`, prompt ends
//!   with `<think></think>`).
//! - `context.thinking == true` maps to [`ReasoningEffort::High`] (`"Reasoning effort is set to high."`, prompt ends
//!   with `<think>`), with `preserve_thinking = true`.
//!
//! Decisions support both plain reads (spec + case user turns followed by closed-thinking `Answer to question`) and
//! queue reads (tool result turn followed by closed-thinking `<tool_call>\n<function={queue}>\n<parameter=answers>\n`).

mod messages;
mod read;
mod reply;
mod test_set;
#[cfg(test)]
mod tests;

use std::path::Path;
use std::sync::Arc;

use gogi_proto::context::{Context, Tool};
use gogi_proto::message::Message;
use nagaya_council::family::{
    Boundary, ControlHit, DecisionInput, Family, FamilyError, RawRead, ReadPlan, Rendering, ReplyParser, ReplyStart,
};
use nagaya_council::template_id::{council_hash, hash16, template_id};
use serde_json::Value;

use crate::encoding::{
    EncodeOptions, EncodeSegment, IM_END, IM_START, Qwen4ChatEncoder, ReasoningEffort, THINK_CLOSE, THINK_OPEN,
    TOOL_CALL_CLOSE, TOOL_CALL_OPEN,
};
use crate::{Error, Tokenizer};

/// The name of the family in the identity and in the template id.
pub const FAMILY: &str = "qwen4";

/// Where in the library the test hook mutates tokens. Test builds only.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Site {
    /// Tokens of a rendered context that ends with a generation prompt.
    Context,
    /// Tokens of a letter or suffix of a raw read.
    Raw,
    /// Tokens of a read plan's prefix.
    Prefix,
    /// Tokens that a read plan step feeds.
    Feed,
}

pub(crate) type HookFn = fn(Site, &mut [u32]);

/// Rendered text and token ids of a segment sequence.
pub(crate) struct Rendered {
    pub(crate) text: String,
    pub(crate) ids: Vec<u32>,
}

/// The Qwen4 family library.
pub struct Qwen4Family {
    tokenizer: Arc<Tokenizer>,
    /// Token id of each letter with a leading space, `A` first (used by plain decision reads).
    letters: Vec<u32>,
    /// Token id of each bare letter, `A` first (used by queue decision reads).
    bare_letters: Vec<u32>,
    /// Stop token ids (`<|im_end|>` and `<|endoftext|>`).
    stop: Vec<u32>,
    template_id: String,
    #[cfg(test)]
    pub(crate) hook: Option<HookFn>,
}

impl std::fmt::Debug for Qwen4Family {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Qwen4Family")
            .field("vocab_size", &self.tokenizer.len())
            .field("letter_count", &self.letters.len())
            .field("template_id", &self.template_id)
            .finish()
    }
}

/// Map `context.thinking` to Qwen4's [`EncodeOptions`] (`preserve_thinking = true`).
pub(crate) fn encode_options(thinking: bool, generation_prompt: bool) -> EncodeOptions {
    let effort = if thinking {
        ReasoningEffort::High
    } else {
        ReasoningEffort::Off
    };
    EncodeOptions {
        add_generation_prompt: generation_prompt,
        enable_thinking: Some(thinking),
        reasoning_effort: Some(effort),
        preserve_thinking: true,
    }
}

pub(crate) fn client(e: Error) -> FamilyError {
    FamilyError::client(e.to_string())
}

pub(crate) fn internal(e: Error) -> FamilyError {
    FamilyError::internal(e.to_string())
}

/// A refusal on client input (chat encoding, Unicode noncharacter, or tool schema) is a 400; everything else is 500.
pub(crate) fn refusal(e: Error) -> FamilyError {
    match e {
        Error::Encoding(_) | Error::Reserved { .. } | Error::Tools(_) => client(e),
        other => internal(other),
    }
}

impl Qwen4Family {
    /// Load `tiktoken.model` and `tokenizer_config.json` from a Qwen4 model folder and compute `template_id`.
    pub fn from_dir(dir: &Path) -> Result<Qwen4Family, Error> {
        Qwen4Family::new(Tokenizer::from_dir(dir)?)
    }

    /// Build the family from a loaded [`Tokenizer`] and compute `template_id` from the fixed test renders.
    pub fn new(tokenizer: Tokenizer) -> Result<Qwen4Family, Error> {
        Qwen4Family::build(tokenizer, None)
    }

    #[cfg(test)]
    pub(crate) fn with_hook(tokenizer: Tokenizer, hook: HookFn) -> Result<Qwen4Family, Error> {
        Qwen4Family::build(tokenizer, Some(hook))
    }

    #[cfg_attr(not(test), allow(unused_variables))]
    fn build(tokenizer: Tokenizer, hook: Option<HookFn>) -> Result<Qwen4Family, Error> {
        for required in [
            IM_START,
            IM_END,
            THINK_OPEN,
            THINK_CLOSE,
            TOOL_CALL_OPEN,
            TOOL_CALL_CLOSE,
        ] {
            if tokenizer.special_id(required).is_none() {
                return Err(Error::Tokenizer(format!(
                    "the vocabulary has no special token {required}. Use a Qwen4 tokenizer."
                )));
            }
        }
        let (letters, bare_letters) = letter_tokens(&tokenizer)?;
        let stop = reply::stop_tokens(&tokenizer)?;
        let mut family = Qwen4Family {
            tokenizer: Arc::new(tokenizer),
            letters,
            bare_letters,
            stop,
            template_id: String::new(),
            #[cfg(test)]
            hook,
        };
        let council = council_hash(&test_set::renders(&family)?);
        let chat_desc = Qwen4ChatEncoder::template_description();
        family.template_id = template_id(&council, FAMILY, &hash16(chat_desc.as_bytes()));
        Ok(family)
    }

    #[cfg_attr(not(test), allow(unused_variables))]
    pub(crate) fn tweak(&self, site: Site, tokens: &mut [u32]) {
        #[cfg(test)]
        if let Some(hook) = self.hook {
            hook(site, tokens);
        }
    }

    /// The underlying Qwen4 tokenizer.
    pub fn tokenizer(&self) -> &Tokenizer {
        &self.tokenizer
    }

    /// `sha256:` hash of `tiktoken.model` (spec 12.3).
    pub fn tokenizer_hash(&self) -> &str {
        self.tokenizer.hash()
    }

    /// The tokenizer, shared with a read plan or reply parser that outlives a borrow.
    pub(crate) fn shared_tokenizer(&self) -> Arc<Tokenizer> {
        Arc::clone(&self.tokenizer)
    }

    /// The number of decision letters `A..=Z` that tokenize to one distinct token in both spaced and bare forms.
    pub fn letter_count(&self) -> usize {
        self.letters.len()
    }

    /// Tokenize a sequence of [`EncodeSegment`]s and keep their concatenated text.
    pub(crate) fn tokenize_segments(&self, segs: &[EncodeSegment]) -> Result<Rendered, FamilyError> {
        let mut text = String::new();
        let mut ids = Vec::new();
        for seg in segs {
            text.push_str(&seg.text);
            ids.extend(
                self.tokenizer
                    .tokenize_segment(&seg.text, seg.allow_special)
                    .map_err(refusal)?,
            );
        }
        Ok(Rendered { text, ids })
    }

    /// Render closed messages through [`Qwen4ChatEncoder`].
    pub(crate) fn run(
        &self,
        messages: &[Value],
        tools: Option<&[Value]>,
        thinking: bool,
        generation_prompt: bool,
    ) -> Result<Rendered, FamilyError> {
        let segs =
            Qwen4ChatEncoder::encode(messages, tools, encode_options(thinking, generation_prompt)).map_err(refusal)?;
        self.tokenize_segments(&segs)
    }

    /// Render `before` messages followed by an open assistant message (`continue: true`, gogi "Continuations"):
    /// - If `open` has a `content` member, any reasoning is closed with `</think>` (trimmed like a closed message),
    ///   and `content` is appended verbatim as data (`allow_special = false`).
    /// - If `open` has no `content` member, `reasoning` is appended verbatim inside `<think>` as data.
    pub(crate) fn run_open(
        &self,
        before: &[Value],
        open: &Message,
        tools: Option<&[Value]>,
        thinking: bool,
    ) -> Result<Rendered, FamilyError> {
        let mut segs = Qwen4ChatEncoder::encode(before, tools, encode_options(thinking, false)).map_err(refusal)?;
        segs.push(EncodeSegment {
            text: format!("{IM_START}assistant\n"),
            allow_special: true,
        });
        segs.push(EncodeSegment {
            text: THINK_OPEN.to_owned(),
            allow_special: true,
        });
        match open.text() {
            Some(content) => {
                if let Some(reasoning) = open.reasoning.as_deref() {
                    let trimmed = reasoning.trim();
                    if !trimmed.is_empty() {
                        segs.push(EncodeSegment {
                            text: trimmed.to_owned(),
                            allow_special: false,
                        });
                    }
                }
                segs.push(EncodeSegment {
                    text: THINK_CLOSE.to_owned(),
                    allow_special: true,
                });
                if !content.is_empty() {
                    segs.push(EncodeSegment {
                        text: content.to_owned(),
                        allow_special: false,
                    });
                }
            }
            None => {
                if let Some(reasoning) = open.reasoning.as_deref()
                    && !reasoning.is_empty()
                {
                    segs.push(EncodeSegment {
                        text: reasoning.to_owned(),
                        allow_special: false,
                    });
                }
                if !thinking {
                    segs.push(EncodeSegment {
                        text: THINK_CLOSE.to_owned(),
                        allow_special: true,
                    });
                }
            }
        }
        self.tokenize_segments(&segs)
    }

    /// Seam check for open continuations (gogi `continuation::seams`): each non-empty open field must tokenize cleanly
    /// on its own without altering earlier tokens.
    fn check_seams(
        &self,
        before: &[Value],
        open: &Message,
        tools: Option<&[Value]>,
        thinking: bool,
    ) -> Result<(), FamilyError> {
        for seam in gogi_proto::continuation::seams(open) {
            let start = self.run_open(before, &seam.before, tools, thinking)?.ids;
            let with = self.run_open(before, &seam.with, tools, thinking)?.ids;
            gogi_proto::continuation::check_seam(seam.field, &start, &with, |ids| self.lossy_text(ids))?;
        }
        Ok(())
    }

    fn lossy_text(&self, ids: &[u32]) -> String {
        let bytes: Vec<u8> = ids
            .iter()
            .flat_map(|&id| self.tokenizer.token_bytes(id).unwrap_or_default())
            .copied()
            .collect();
        String::from_utf8_lossy(&bytes).into_owned()
    }

    /// The control text hits in `text`, labeled with `place`.
    pub(crate) fn hits(&self, place: &str, text: &str) -> Vec<ControlHit> {
        self.tokenizer
            .control_hits(text)
            .into_iter()
            .map(|token| ControlHit {
                place: place.to_string(),
                token,
            })
            .collect()
    }
}

/// Token ids of `A..=Z` in spaced (`" A"`) and bare (`"A"`) forms. Stops at the first letter that is not one distinct
/// token in both forms. Requires at least two letters.
fn letter_tokens(tokenizer: &Tokenizer) -> Result<(Vec<u32>, Vec<u32>), Error> {
    let one = |text: &str| -> Result<Option<u32>, Error> {
        let ids = tokenizer.tokenize_segment(text, false)?;
        Ok(match ids.as_slice() {
            [id] => Some(*id),
            _ => None,
        })
    };
    let (mut spaced, mut bare): (Vec<u32>, Vec<u32>) = (Vec::new(), Vec::new());
    for letter in 'A'..='Z' {
        match (one(&format!(" {letter}"))?, one(&letter.to_string())?) {
            (Some(s), Some(b)) if !spaced.contains(&s) && !bare.contains(&b) => {
                spaced.push(s);
                bare.push(b);
            }
            _ => break,
        }
    }
    if spaced.len() < 2 {
        return Err(Error::Tokenizer(format!(
            "only {} of the letters A to Z are one token each. A question needs at least two.",
            spaced.len()
        )));
    }
    Ok((spaced, bare))
}

impl Family for Qwen4Family {
    fn render(&self, context: &Context, generation_prompt: bool) -> Result<Rendering, FamilyError> {
        context.check()?;
        let tools = messages::tools_value(&context.tools);
        let messages: Vec<Value> = context.messages.iter().map(messages::message_value).collect();
        let thinking = context.thinking;
        let open = context.open();
        let base = match open {
            Some(open) => {
                let before = &messages[..messages.len() - 1];
                self.check_seams(before, open, tools.as_deref(), thinking)?;
                self.run_open(before, open, tools.as_deref(), thinking)?
            }
            None => self.run(&messages, tools.as_deref(), thinking, false)?,
        };
        let end = base.ids.len();
        let mut tokens = if generation_prompt && open.is_none() {
            let whole = self.run(&messages, tools.as_deref(), thinking, true)?.ids;
            if !whole.starts_with(&base.ids) {
                return Err(FamilyError::internal(
                    "the generation prompt does not extend the rendering of the context. The encoder changed shape.",
                ));
            }
            whole
        } else {
            base.ids.clone()
        };
        let last = messages.len() - 1;
        let mut boundaries: Vec<Boundary> = Vec::new();
        for (i, message) in context.messages.iter().enumerate().take(last) {
            if !message.snap {
                continue;
            }
            let part = self.run(&messages[..=i], tools.as_deref(), thinking, false)?;
            let after = boundaries.last().map_or(0, |b| b.tokens);
            if base.ids.starts_with(&part.ids) && part.ids.len() > after && part.ids.len() < end {
                boundaries.push(Boundary {
                    message: i,
                    tokens: part.ids.len(),
                });
            }
        }
        boundaries.push(Boundary {
            message: last,
            tokens: end,
        });
        if generation_prompt && open.is_none() {
            self.tweak(Site::Context, &mut tokens);
        }
        let control_text = context
            .messages
            .iter()
            .enumerate()
            .flat_map(|(i, m)| {
                let place = format!("message:{i}");
                messages::message_strings(m)
                    .into_iter()
                    .flat_map(|s| self.hits(&place, s))
                    .collect::<Vec<_>>()
            })
            .collect();
        Ok(Rendering {
            tokens,
            end,
            boundaries,
            control_text,
            media: Vec::new(),
        })
    }

    fn decision_read(&self, input: &DecisionInput<'_>) -> Result<Box<dyn ReadPlan>, FamilyError> {
        read::decision_read(self, input)
    }

    fn raw_read(&self, letters: &[String], suffixes: &[String]) -> Result<RawRead, FamilyError> {
        read::raw_read(self, letters, suffixes)
    }

    fn reply_parser(&self, start: ReplyStart, tools: &[Tool]) -> Result<Box<dyn ReplyParser>, FamilyError> {
        reply::reply_parser(self, start, tools)
    }

    fn tokenize(&self, text: &str) -> Result<Vec<u32>, FamilyError> {
        self.tokenizer.tokenize_segment(text, false).map_err(refusal)
    }

    fn tokenize_special(&self, text: &str) -> Result<Vec<u32>, FamilyError> {
        self.tokenizer.tokenize_segment(text, true).map_err(refusal)
    }

    fn detokenize(&self, tokens: &[u32]) -> Result<String, FamilyError> {
        self.tokenizer.decode(tokens).map_err(|e| match e {
            Error::TokenId { .. } => FamilyError::client_param("tokens", e.to_string()),
            Error::Bytes(_) => {
                FamilyError::client_param("tokens", format!("{e}. Send the tokens of whole characters."))
            }
            other => internal(other),
        })
    }

    fn pieces(&self, tokens: &[u32]) -> Result<Vec<String>, FamilyError> {
        self.tokenizer.pieces(tokens).map_err(|e| match e {
            Error::TokenId { .. } | Error::Bytes(_) => FamilyError::client_param("tokens", e.to_string()),
            other => internal(other),
        })
    }

    fn template_id(&self) -> &str {
        &self.template_id
    }

    fn vocab_size(&self) -> usize {
        self.tokenizer.len()
    }

    fn thinks(&self) -> bool {
        true
    }

    fn latent_record(&self, first: usize, count: usize, width: usize) -> Option<(u32, Vec<u8>)> {
        let pad = self.tokenizer.special_id("<|endoftext|>")?;
        let word = |value: usize| u32::try_from(value).expect("a latent span fits in 32 bits");
        let mut record = Vec::with_capacity(32);
        record.extend(5u32.to_le_bytes());
        record.extend(word(count).to_le_bytes());
        record.extend((first as u64).to_le_bytes());
        for value in [width, 0, 0, 0] {
            record.extend(word(value).to_le_bytes());
        }
        Some((pad, record))
    }
}
