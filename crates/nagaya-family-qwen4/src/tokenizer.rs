//! Pure Rust `tiktoken.model` byte-level BPE tokenizer for Qwen4 (`tokenization_qwen4.py`).
//!
//! Qwen4 uses 248,044 base BPE tokens loaded from `tiktoken.model` (lines of `<base64_bytes> <rank>`) plus 276
//! special/reserved token slots (`248044..248320`) named in `tokenizer_config.json`.
//!
//! `tokenize_segment(text, allow_special)` matches `Qwen4Tokenizer.tokenize_segment`:
//! - `allow_special = true`: matches control/special tokens longest-first before BPE (for chat scaffolding).
//! - `allow_special = false`: encodes all text through BPE as ordinary bytes (anti-injection for client/tool data).

use std::collections::HashMap;
use std::path::Path;

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64;
use nagaya_jinja::chars::{is_letter, is_mark, is_number, is_space};
use sha2::{Digest, Sha256};

use crate::Error;

/// Total padded Qwen4 vocabulary size (`config.text_config.vocab_size`).
pub const VOCAB_SIZE: usize = 248_320;

/// Base BPE tokens in `tiktoken.model`.
pub const BASE_TOKENS: usize = 248_044;

/// Reserved special token slots after `BASE_TOKENS` (`tokenization_qwen4.py`).
pub const RESERVED_SPECIAL_TOKENS: usize = 276;

/// True for any of the 66 Unicode noncharacters (`U+FDD0..=U+FDEF`, `U+xxFFFE`, `U+xxFFFF`; spec 11.3).
pub fn is_noncharacter(c: char) -> bool {
    let cp = c as u32;
    (0xFDD0..=0xFDEF).contains(&cp) || cp & 0xFFFE == 0xFFFE
}

/// Refuse text containing any Unicode noncharacter, naming the code point and character offset.
pub fn check_text(text: &str) -> Result<(), Error> {
    if let Some((offset, ch)) = text.chars().enumerate().find(|(_, c)| is_noncharacter(*c)) {
        return Err(Error::Reserved { ch, offset });
    }
    Ok(())
}

/// Compute `sha256:<64 hex digits>` over `bytes` (spec 12.3).
pub fn sha256_of(bytes: &[u8]) -> String {
    let hex: String = Sha256::digest(bytes).iter().map(|b| format!("{b:02x}")).collect();
    format!("sha256:{hex}")
}

/// The Qwen4 byte-level BPE tokenizer.
pub struct Tokenizer {
    /// Rank lookup for base BPE tokens (raw bytes -> token id).
    encoder: HashMap<Vec<u8>, u32>,
    /// Raw bytes for every token id `0..vocab_size` (special tokens hold their UTF-8 string bytes).
    decoder: Vec<Vec<u8>>,
    /// Special tokens by exact text.
    special_to_id: HashMap<String, u32>,
    /// Special tokens sorted longest-first for greedy matching when `allow_special = true`.
    specials_longest_first: Vec<(String, u32)>,
    /// Index from first UTF-8 byte -> indices into `specials_longest_first`.
    special_start: [Vec<usize>; 256],
    /// `sha256:` digest of `tiktoken.model` bytes (spec 12.3).
    hash: String,
    /// Number of base BPE tokens (before special slots).
    num_base_tokens: usize,
}

impl std::fmt::Debug for Tokenizer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Tokenizer")
            .field("vocab_size", &self.decoder.len())
            .field("num_base_tokens", &self.num_base_tokens)
            .field("specials", &self.special_to_id.len())
            .field("hash", &self.hash)
            .finish()
    }
}

impl Tokenizer {
    /// Load `tiktoken.model` and `tokenizer_config.json` from a Qwen4 model folder.
    pub fn from_dir(dir: &Path) -> Result<Self, Error> {
        let vocab_path = dir.join("tiktoken.model");
        let config_path = dir.join("tokenizer_config.json");
        let tiktoken_bytes = std::fs::read(&vocab_path).map_err(|source| Error::Io {
            path: vocab_path.display().to_string(),
            source,
        })?;
        let config_bytes = std::fs::read(&config_path).map_err(|source| Error::Io {
            path: config_path.display().to_string(),
            source,
        })?;
        Self::from_tiktoken_and_config(&tiktoken_bytes, &config_bytes)
    }

    /// Parse a full Qwen4 `tiktoken.model` and `tokenizer_config.json`, verifying `VOCAB_SIZE`.
    pub fn from_tiktoken_and_config(tiktoken_bytes: &[u8], config_bytes: &[u8]) -> Result<Self, Error> {
        let tok = Self::from_tiktoken_and_config_unchecked(tiktoken_bytes, config_bytes, RESERVED_SPECIAL_TOKENS)?;
        if tok.len() != VOCAB_SIZE {
            return Err(Error::Tokenizer(format!(
                "unexpected Qwen4 vocabulary size {}, expected {VOCAB_SIZE} ({BASE_TOKENS} base + {RESERVED_SPECIAL_TOKENS} reserved). Use a Qwen4 model folder.",
                tok.len()
            )));
        }
        Ok(tok)
    }

    /// Parse tiktoken BPE lines and `added_tokens_decoder` from `tokenizer_config.json` with a caller-chosen
    /// reserved slot count (used by unit tests with synthetic vocabularies as well as the full loader).
    pub fn from_tiktoken_and_config_unchecked(
        tiktoken_bytes: &[u8],
        config_bytes: &[u8],
        reserved_special_slots: usize,
    ) -> Result<Self, Error> {
        let hash = sha256_of(tiktoken_bytes);
        let text = std::str::from_utf8(tiktoken_bytes)
            .map_err(|e| Error::Tokenizer(format!("tiktoken.model is not valid UTF-8: {e}")))?;

        let mut base_entries: Vec<(Vec<u8>, u32)> = Vec::new();
        for (line_no, line) in text.lines().enumerate() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let mut parts = trimmed.split_whitespace();
            let b64 = parts.next().ok_or_else(|| {
                Error::Tokenizer(format!("tiktoken.model line {}: missing base64 token", line_no + 1))
            })?;
            let rank_str = parts
                .next()
                .ok_or_else(|| Error::Tokenizer(format!("tiktoken.model line {}: missing rank", line_no + 1)))?;
            if parts.next().is_some() {
                return Err(Error::Tokenizer(format!(
                    "tiktoken.model line {}: unexpected extra fields",
                    line_no + 1
                )));
            }
            let raw = BASE64.decode(b64).map_err(|e| {
                Error::Tokenizer(format!(
                    "tiktoken.model line {}: invalid base64 {b64:?}: {e}",
                    line_no + 1
                ))
            })?;
            let rank: u32 = rank_str.parse().map_err(|e| {
                Error::Tokenizer(format!(
                    "tiktoken.model line {}: invalid rank {rank_str:?}: {e}",
                    line_no + 1
                ))
            })?;
            base_entries.push((raw, rank));
        }

        let num_base_tokens = base_entries.len();
        if num_base_tokens == 0 {
            return Err(Error::Tokenizer("tiktoken.model contains no base tokens".to_owned()));
        }

        let total = num_base_tokens
            .checked_add(reserved_special_slots)
            .ok_or_else(|| Error::Tokenizer("vocabulary size overflow".to_owned()))?;
        let mut decoder: Vec<Option<Vec<u8>>> = vec![None; total];
        let mut encoder = HashMap::with_capacity(num_base_tokens);
        for (raw, rank) in base_entries {
            let idx = rank as usize;
            if idx >= num_base_tokens {
                return Err(Error::Tokenizer(format!(
                    "base token rank {rank} is outside 0..{num_base_tokens}; tiktoken.model ranks must be contiguous"
                )));
            }
            if decoder[idx].is_some() {
                return Err(Error::Tokenizer(format!(
                    "duplicate base token rank {rank} in tiktoken.model"
                )));
            }
            if encoder.insert(raw.clone(), rank).is_some() {
                return Err(Error::Tokenizer(format!("duplicate base token bytes at rank {rank}")));
            }
            decoder[idx] = Some(raw);
        }

        let cfg: serde_json::Value = serde_json::from_slice(config_bytes)
            .map_err(|e| Error::Tokenizer(format!("tokenizer_config.json is not valid JSON: {e}")))?;
        let mut known_specials: HashMap<usize, String> = HashMap::new();
        if let Some(added) = cfg.get("added_tokens_decoder").and_then(|v| v.as_object()) {
            for (id_str, entry) in added {
                let id: usize = id_str
                    .parse()
                    .map_err(|e| Error::Tokenizer(format!("invalid added_tokens_decoder id {id_str:?}: {e}")))?;
                let content = match entry {
                    serde_json::Value::String(s) => s.clone(),
                    serde_json::Value::Object(obj) => obj
                        .get("content")
                        .and_then(|v| v.as_str())
                        .ok_or_else(|| {
                            Error::Tokenizer(format!("added_tokens_decoder[{id}] is missing string field `content`"))
                        })?
                        .to_owned(),
                    _ => {
                        return Err(Error::Tokenizer(format!(
                            "added_tokens_decoder[{id}] has unsupported value type"
                        )));
                    }
                };
                if content.is_empty() {
                    return Err(Error::Tokenizer(format!("added token {id} has empty text")));
                }
                if content.chars().any(is_noncharacter) {
                    return Err(Error::Tokenizer(format!(
                        "added token {id} ({content:?}) contains a Unicode noncharacter"
                    )));
                }
                if id < num_base_tokens || id >= total {
                    return Err(Error::Tokenizer(format!(
                        "added token id {id} is outside special range {num_base_tokens}..{total}"
                    )));
                }
                known_specials.insert(id, content);
            }
        }

        let mut special_to_id = HashMap::with_capacity(reserved_special_slots);
        let mut specials_longest_first = Vec::with_capacity(reserved_special_slots);
        for (id, slot) in decoder.iter_mut().enumerate().take(total).skip(num_base_tokens) {
            let content = known_specials
                .remove(&id)
                .unwrap_or_else(|| format!("<|reserved_token_{id}|>"));
            let id_u32 = u32::try_from(id).map_err(|_| Error::Tokenizer("token id exceeds u32".to_owned()))?;
            if special_to_id.insert(content.clone(), id_u32).is_some() {
                return Err(Error::Tokenizer(format!("duplicate special token text {content:?}")));
            }
            *slot = Some(content.as_bytes().to_vec());
            specials_longest_first.push((content, id_u32));
        }

        specials_longest_first.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then_with(|| a.0.cmp(&b.0)));
        let mut special_start: [Vec<usize>; 256] = std::array::from_fn(|_| Vec::new());
        for (i, (text, _)) in specials_longest_first.iter().enumerate() {
            if let Some(&first) = text.as_bytes().first() {
                special_start[first as usize].push(i);
            }
        }

        let decoder: Vec<Vec<u8>> = decoder
            .into_iter()
            .enumerate()
            .map(|(i, slot)| slot.ok_or_else(|| Error::Tokenizer(format!("missing token entry for id {i}"))))
            .collect::<Result<_, _>>()?;

        Ok(Self {
            encoder,
            decoder,
            special_to_id,
            specials_longest_first,
            special_start,
            hash,
            num_base_tokens,
        })
    }

    /// `sha256:` hash of `tiktoken.model` (spec 12.3).
    pub fn hash(&self) -> &str {
        &self.hash
    }

    /// Total vocabulary size including reserved special slots.
    pub fn len(&self) -> usize {
        self.decoder.len()
    }

    /// True when the vocabulary is empty.
    pub fn is_empty(&self) -> bool {
        self.decoder.is_empty()
    }

    /// Number of base BPE tokens before the special token range.
    pub fn num_base_tokens(&self) -> usize {
        self.num_base_tokens
    }

    /// Look up a special token id by its exact control string (e.g. `<|im_start|>`).
    pub fn special_id(&self, text: &str) -> Option<u32> {
        self.special_to_id.get(text).copied()
    }

    /// The special token texts that `text` spells, in order of position. At one position the longest text wins.
    ///
    /// A family library reports these as control text. It tokenizes client text with `allow_special = false`, so no
    /// hit becomes a special token.
    pub fn control_hits(&self, text: &str) -> Vec<String> {
        let mut hits = Vec::new();
        let bytes = text.as_bytes();
        let mut at = 0usize;
        while at < bytes.len() {
            if let Some((len, _)) = self.special_at(bytes, at) {
                hits.push(text[at..at + len].to_owned());
                at += len;
            } else {
                at += text[at..].chars().next().expect("at is on a char boundary").len_utf8();
            }
        }
        hits
    }

    /// Encode one segment matching `Qwen4Tokenizer.tokenize_segment(text, allow_special=...)`.
    /// Refuses Unicode noncharacters (spec 11.3).
    pub fn tokenize_segment(&self, text: &str, allow_special: bool) -> Result<Vec<u32>, Error> {
        check_text(text)?;
        if text.is_empty() {
            return Ok(Vec::new());
        }
        if !allow_special {
            return self.encode_ordinary(text);
        }
        let mut ids = Vec::new();
        let bytes = text.as_bytes();
        let mut plain_start = 0usize;
        let mut at = 0usize;
        while at < bytes.len() {
            if let Some((len, id)) = self.special_at(bytes, at) {
                if plain_start < at {
                    self.encode_ordinary_into(&text[plain_start..at], &mut ids)?;
                }
                ids.push(id);
                at += len;
                plain_start = at;
            } else {
                at += text[at..].chars().next().expect("at is on a char boundary").len_utf8();
            }
        }
        if plain_start < bytes.len() {
            self.encode_ordinary_into(&text[plain_start..], &mut ids)?;
        }
        Ok(ids)
    }

    /// Encode text with special tokens disallowed (`allow_special = false`).
    pub fn encode_ordinary(&self, text: &str) -> Result<Vec<u32>, Error> {
        check_text(text)?;
        let mut ids = Vec::new();
        self.encode_ordinary_into(text, &mut ids)?;
        Ok(ids)
    }

    fn encode_ordinary_into(&self, text: &str, ids: &mut Vec<u32>) -> Result<(), Error> {
        for piece in pretokenize(text) {
            self.bpe_encode(piece.as_bytes(), ids)?;
        }
        Ok(())
    }

    /// Byte-pair merge matching `tiktoken`: repeatedly merge the lowest-rank adjacent pair.
    fn bpe_encode(&self, piece: &[u8], ids: &mut Vec<u32>) -> Result<(), Error> {
        if piece.is_empty() {
            return Ok(());
        }
        if let Some(&id) = self.encoder.get(piece) {
            ids.push(id);
            return Ok(());
        }
        let mut parts: Vec<(usize, usize)> = (0..piece.len()).map(|i| (i, i + 1)).collect();
        while parts.len() >= 2 {
            let mut best_rank = u32::MAX;
            let mut best_idx = None;
            for i in 0..parts.len() - 1 {
                let merged = &piece[parts[i].0..parts[i + 1].1];
                if let Some(&rank) = self.encoder.get(merged)
                    && rank < best_rank
                {
                    best_rank = rank;
                    best_idx = Some(i);
                }
            }
            let Some(i) = best_idx else { break };
            parts[i].1 = parts[i + 1].1;
            parts.remove(i + 1);
        }
        for (start, end) in parts {
            let slice = &piece[start..end];
            let Some(&id) = self.encoder.get(slice) else {
                return Err(Error::Tokenizer(format!(
                    "BPE piece {slice:?} is missing from the base vocabulary; single-byte tokens 0..256 must be present."
                )));
            };
            ids.push(id);
        }
        Ok(())
    }

    fn special_at(&self, bytes: &[u8], at: usize) -> Option<(usize, u32)> {
        let rest = &bytes[at..];
        for &idx in &self.special_start[rest[0] as usize] {
            let (text, id) = &self.specials_longest_first[idx];
            if rest.starts_with(text.as_bytes()) {
                return Some((text.len(), *id));
            }
        }
        None
    }

    fn check_id(&self, id: u32) -> Result<usize, Error> {
        let idx = id as usize;
        if idx < self.decoder.len() {
            Ok(idx)
        } else {
            Err(Error::TokenId {
                id,
                count: self.decoder.len(),
            })
        }
    }

    /// Raw bytes for one token id.
    pub fn token_bytes(&self, id: u32) -> Result<&[u8], Error> {
        Ok(&self.decoder[self.check_id(id)?])
    }

    /// Decode a sequence of token ids strictly into UTF-8 text.
    pub fn decode(&self, ids: &[u32]) -> Result<String, Error> {
        let mut bytes = Vec::new();
        for &id in ids {
            bytes.extend_from_slice(self.token_bytes(id)?);
        }
        String::from_utf8(bytes).map_err(|e| Error::Bytes(format!("decoded token bytes are not valid UTF-8: {e}")))
    }

    /// Decode a sequence of token ids with lossy UTF-8 replacement (matching `tiktoken.decode` with `errors='replace'`).
    pub fn decode_lossy(&self, ids: &[u32]) -> Result<String, Error> {
        let mut bytes = Vec::new();
        for &id in ids {
            bytes.extend_from_slice(self.token_bytes(id)?);
        }
        Ok(String::from_utf8_lossy(&bytes).into_owned())
    }

    /// Individual token pieces with lossy UTF-8 per token (spec 11.4b).
    pub fn pieces(&self, ids: &[u32]) -> Result<Vec<String>, Error> {
        ids.iter()
            .map(|&id| Ok(String::from_utf8_lossy(self.token_bytes(id)?).into_owned()))
            .collect()
    }
}

/// Split `text` according to Qwen4's `pat_str` regex (`tokenization_qwen4.py`):
/// `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
pub fn pretokenize(text: &str) -> Vec<&str> {
    let chars: Vec<char> = text.chars().collect();
    let mut offsets = Vec::with_capacity(chars.len() + 1);
    let mut at = 0;
    for c in &chars {
        offsets.push(at);
        at += c.len_utf8();
    }
    offsets.push(at);
    let mut words = Vec::new();
    let mut i = 0;
    while i < chars.len() {
        let end = word_end(&chars, i);
        assert!(end > i, "pretokenize matched empty span at char {i}");
        words.push(&text[offsets[i]..offsets[end]]);
        i = end;
    }
    words
}

fn is_crlf(c: char) -> bool {
    c == '\r' || c == '\n'
}

fn is_letter_or_mark(c: char) -> bool {
    is_letter(c) || is_mark(c)
}

fn is_other(c: char) -> bool {
    !is_space(c) && !is_letter(c) && !is_mark(c) && !is_number(c)
}

fn run(chars: &[char], from: usize, class: impl Fn(char) -> bool) -> usize {
    from + chars[from..].iter().take_while(|&&c| class(c)).count()
}

fn word_end(chars: &[char], i: usize) -> usize {
    let c = chars[i];
    // 1. English contractions (case-insensitive).
    if c == '\'' {
        let rest = |k: usize| chars.get(i + k).copied();
        match rest(1) {
            Some('s' | 'S' | 't' | 'T' | 'm' | 'M' | 'd' | 'D') => return i + 2,
            Some('r' | 'R') if matches!(rest(2), Some('e' | 'E')) => return i + 3,
            Some('v' | 'V') if matches!(rest(2), Some('e' | 'E')) => return i + 3,
            Some('l' | 'L') if matches!(rest(2), Some('l' | 'L')) => return i + 3,
            _ => {}
        }
    }
    // 2. Optional non-CR/LF/letter/number prefix + one or more letters/marks.
    if !is_crlf(c) && !is_letter(c) && !is_number(c) && chars.get(i + 1).is_some_and(|&n| is_letter_or_mark(n)) {
        return run(chars, i + 1, is_letter_or_mark);
    }
    if is_letter_or_mark(c) {
        return run(chars, i, is_letter_or_mark);
    }
    // 3. Single digit/number.
    if is_number(c) {
        return i + 1;
    }
    // 4. Optional single space + non-space/letter/mark/number run + trailing CR/LF.
    let start = if c == ' ' && chars.get(i + 1).is_some_and(|&n| is_other(n)) {
        i + 1
    } else {
        i
    };
    if is_other(chars[start]) {
        return run(chars, run(chars, start, is_other), is_crlf);
    }
    // 5-7. Whitespace rules.
    let end = run(chars, i, is_space);
    if let Some(last) = chars[i..end].iter().rposition(|&c| is_crlf(c)) {
        return i + last + 1;
    }
    if end == chars.len() {
        return end;
    }
    if end - 1 > i {
        return end - 1;
    }
    end
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_tokenizer() -> Tokenizer {
        // All 256 raw single bytes (ranks 0..256), plus a few multi-byte merges.
        let mut lines = Vec::new();
        for b in 0u8..=255 {
            lines.push(format!("{} {}", BASE64.encode([b]), b));
        }
        // Rank 256: "th", 257: "in", 258: "ink", 259: "think", 260: " <"
        let extras: &[&[u8]] = &[b"th", b"in", b"ink", b"think", b" <"];
        for (i, bytes) in extras.iter().enumerate() {
            lines.push(format!("{} {}", BASE64.encode(bytes), 256 + i));
        }
        let tiktoken = lines.join("\n");
        let cfg = serde_json::json!({
            "added_tokens_decoder": {
                "261": { "content": "<|im_start|>", "special": true },
                "262": { "content": "<|im_end|>", "special": true },
                "263": { "content": "<think>", "special": true },
                "264": { "content": "</think>", "special": true },
                "265": { "content": "<tool_call>", "special": true },
                "266": { "content": "</tool_call>", "special": true }
            }
        });
        Tokenizer::from_tiktoken_and_config_unchecked(tiktoken.as_bytes(), cfg.to_string().as_bytes(), 8)
            .expect("valid synthetic tiktoken vocabulary")
    }

    #[test]
    fn allow_special_distinguishes_control_tokens_from_data() {
        let tok = synthetic_tokenizer();
        // Scaffolding: <think> becomes control token 263.
        assert_eq!(tok.tokenize_segment("<think>", true).unwrap(), vec![263]);
        // Data: " <think>" stays ordinary BPE bytes (" <" = 260, "think" = 259, ">" = b'>' = 62).
        assert_eq!(
            tok.tokenize_segment(" <think>", false).unwrap(),
            vec![260, 259, u32::from(b'>')]
        );
        assert_eq!(tok.decode(&[260, 259, u32::from(b'>')]).unwrap(), " <think>");
        assert_eq!(tok.decode(&[263]).unwrap(), "<think>");
    }

    #[test]
    fn refuses_unicode_noncharacters() {
        let tok = synthetic_tokenizer();
        let err = tok.tokenize_segment("hello\u{FDD0}world", false).unwrap_err();
        match err {
            Error::Reserved { ch, offset } => {
                assert_eq!(ch, '\u{FDD0}');
                assert_eq!(offset, 5);
            }
            other => panic!("expected Reserved error, got {other:?}"),
        }
        assert!(matches!(
            tok.tokenize_segment("a\u{FFFF}", true),
            Err(Error::Reserved {
                ch: '\u{FFFF}',
                offset: 1
            })
        ));
    }

    #[test]
    fn pretokenize_matches_qwen4_rules() {
        assert_eq!(
            pretokenize("Don't stop 42!\n  hi"),
            vec!["Don", "'t", " stop", " ", "4", "2", "!\n", " ", " hi"]
        );
    }

    #[test]
    fn reserved_slots_fill_default_names_and_hash_is_sha256() {
        let tok = synthetic_tokenizer();
        assert_eq!(tok.len(), 261 + 8);
        assert_eq!(tok.special_id("<|reserved_token_267|>"), Some(267));
        assert_eq!(tok.special_id("<|reserved_token_268|>"), Some(268));
        assert!(tok.hash().starts_with("sha256:"));
        assert_eq!(tok.hash().len(), "sha256:".len() + 64);
    }

    #[test]
    fn control_hits_reports_special_tokens_in_order() {
        let tok = synthetic_tokenizer();
        assert_eq!(
            tok.control_hits("a <think> b <|im_end|> c </tool_call>"),
            vec!["<think>", "<|im_end|>", "</tool_call>"]
        );
        assert!(tok.control_hits("plain text").is_empty());
    }
}
