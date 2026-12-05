//! Per-token row metadata (`Segment::meta`) parsing and validation for `mk-qwen4-gfx1151`.
//!
//! Each record is 32 little-endian bytes (`docs/engine-abi.md`, `nagaya-mk-lfm3-bmg/src/media.rs`):
//! - `[0..4]`  `kind: u32` (`5` = latent embedding rows; `1` = image patch rows when vision lands)
//! - `[4..8]`  `count: u32` (number of consecutive positions covered by the span)
//! - `[8..16]` `first: u64` (first sequence position of the span)
//! - `[16..20]` `a: u32` (for kind 5: row width in `f32` elements, must equal `EMBD = 2048`)
//! - `[20..32]` `b, c, d: u32` (must be `0` for kind 5)

use crate::spec::EMBD;

/// Byte length of one metadata record.
pub const RECORD_BYTES: usize = 32;
/// Metadata record kind for latent / soft input embedding rows (`docs/engine-abi.md`).
pub const LATENT_KIND: u32 = 5;
/// Placeholder token ID expected at latent/soft positions (`pad_token_id` / `<|endoftext|>`).
pub const LATENT_PLACEHOLDER: u32 = 248_044;

/// A validated latent span within one segment, sliced to the current pass window.
#[derive(Clone, Debug, PartialEq)]
pub struct LatentOverride {
    /// Row index inside the pass (`0..pass_tokens`).
    pub pass_row: u32,
    /// `EMBD` (`2048`) finite `f32` embedding values replacing `embed_tokens[placeholder]`.
    pub values: Vec<f32>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct LatentSpan {
    first: u64,
    count: u32,
}

/// Parse and validate `meta` + `rows` for a single segment of `tokens` starting at sequence position `start`,
/// returning the per-pass row overrides offset by `pass_row_base`.
pub fn parse_latent_segment(
    seg_index: usize,
    start: u64,
    tokens: &[u32],
    meta: &[u8],
    rows: &[u8],
    pass_row_base: u32,
) -> Result<Vec<LatentOverride>, String> {
    if meta.is_empty() {
        if !rows.is_empty() {
            return Err(format!(
                "segment {seg_index} carries {} row bytes with empty metadata; send a 32-byte kind-5 record for each latent span",
                rows.len()
            ));
        }
        return Ok(Vec::new());
    }
    if !meta.len().is_multiple_of(RECORD_BYTES) {
        return Err(format!(
            "segment {seg_index} metadata is {} bytes, not a multiple of {RECORD_BYTES}",
            meta.len()
        ));
    }
    let seg_end = start + tokens.len() as u64;
    let mut spans = Vec::with_capacity(meta.len() / RECORD_BYTES);
    let mut prev_end: Option<u64> = None;
    for (rec_idx, chunk) in meta.as_chunks::<RECORD_BYTES>().0.iter().enumerate() {
        let kind = u32::from_le_bytes(chunk[0..4].try_into().unwrap());
        let count = u32::from_le_bytes(chunk[4..8].try_into().unwrap());
        let first = u64::from_le_bytes(chunk[8..16].try_into().unwrap());
        let w = u32::from_le_bytes(chunk[16..20].try_into().unwrap());
        let p1 = u32::from_le_bytes(chunk[20..24].try_into().unwrap());
        let p2 = u32::from_le_bytes(chunk[24..28].try_into().unwrap());
        let p3 = u32::from_le_bytes(chunk[28..32].try_into().unwrap());
        if kind != LATENT_KIND {
            return Err(format!(
                "segment {seg_index} metadata record {rec_idx} has kind {kind}; the Qwen4 engine currently accepts kind {LATENT_KIND} (latent rows)"
            ));
        }
        if count == 0 {
            return Err(format!(
                "segment {seg_index} metadata record {rec_idx} has count 0; give at least one latent position"
            ));
        }
        if w != EMBD {
            return Err(format!(
                "segment {seg_index} metadata record {rec_idx} has width {w}, expected {EMBD}"
            ));
        }
        if p1 != 0 || p2 != 0 || p3 != 0 {
            return Err(format!(
                "segment {seg_index} metadata record {rec_idx} has non-zero reserved words [{p1}, {p2}, {p3}]"
            ));
        }
        let span_end = first.checked_add(u64::from(count)).ok_or_else(|| {
            format!("segment {seg_index} metadata record {rec_idx}: first {first} + count {count} overflows u64")
        })?;
        if let Some(prev) = prev_end
            && first < prev
        {
            return Err(format!(
                "segment {seg_index} metadata record {rec_idx} starts at {first}, overlapping or out of order after {prev}"
            ));
        }
        if span_end <= start || first >= seg_end {
            return Err(format!(
                "segment {seg_index} metadata record {rec_idx} covers {first}..{span_end}, outside segment positions {start}..{seg_end}"
            ));
        }
        prev_end = Some(span_end);
        spans.push(LatentSpan { first, count });
    }

    let row_bytes = (EMBD as usize) * 4;
    let want_bytes: usize = spans
        .iter()
        .try_fold(0usize, |acc, s| {
            acc.checked_add((s.count as usize).checked_mul(row_bytes)?)
        })
        .ok_or_else(|| format!("segment {seg_index}: latent row byte length overflows usize"))?;
    if rows.len() != want_bytes {
        return Err(format!(
            "segment {seg_index} carries {} row bytes, expected {want_bytes} for {} latent positions of width {EMBD}",
            rows.len(),
            want_bytes / row_bytes
        ));
    }

    let mut overrides = Vec::new();
    let mut byte_cursor = 0usize;
    for span in spans {
        let span_end = span.first + u64::from(span.count);
        let take_start = span.first.max(start);
        let take_end = span_end.min(seg_end);
        for pos in take_start..take_end {
            let local_idx = (pos - start) as usize;
            if tokens[local_idx] != LATENT_PLACEHOLDER {
                return Err(format!(
                    "segment {seg_index} position {pos} is inside a latent span with token {}, expected placeholder {LATENT_PLACEHOLDER}",
                    tokens[local_idx]
                ));
            }
            let row_in_span = (pos - span.first) as usize;
            let off = byte_cursor + row_in_span * row_bytes;
            let raw = &rows[off..off + row_bytes];
            let mut values = Vec::with_capacity(EMBD as usize);
            for (d, b) in raw.as_chunks::<4>().0.iter().enumerate() {
                let v = f32::from_le_bytes(*b);
                if !v.is_finite() {
                    return Err(format!(
                        "segment {seg_index} latent row at position {pos} element {d} is not finite ({v})"
                    ));
                }
                values.push(v);
            }
            overrides.push(LatentOverride {
                pass_row: pass_row_base + local_idx as u32,
                values,
            });
        }
        byte_cursor += (span.count as usize) * row_bytes;
    }
    Ok(overrides)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn latent_meta(first: u64, count: u32, width: u32) -> Vec<u8> {
        let mut out = Vec::with_capacity(RECORD_BYTES);
        out.extend(LATENT_KIND.to_le_bytes());
        out.extend(count.to_le_bytes());
        out.extend(first.to_le_bytes());
        out.extend(width.to_le_bytes());
        out.extend([0u8; 12]);
        out
    }

    #[test]
    fn parses_valid_latent_span_and_rejects_bad_kind_width_placeholder_and_nan() {
        let row: Vec<f32> = (0..EMBD as usize).map(|i| (i as f32) * 0.001).collect();
        let bytes: Vec<u8> = row.iter().flat_map(|v| v.to_le_bytes()).collect();
        let meta = latent_meta(10, 1, EMBD);
        let parsed = parse_latent_segment(0, 10, &[LATENT_PLACEHOLDER], &meta, &bytes, 3).unwrap();
        assert_eq!(parsed.len(), 1);
        assert_eq!(parsed[0].pass_row, 3);
        assert_eq!(parsed[0].values, row);

        // Wrong placeholder
        assert!(parse_latent_segment(0, 10, &[42], &meta, &bytes, 0).is_err());
        // Wrong width
        let bad_w = latent_meta(10, 1, 1024);
        assert!(parse_latent_segment(0, 10, &[LATENT_PLACEHOLDER], &bad_w, &bytes, 0).is_err());
        // Wrong byte length
        assert!(parse_latent_segment(0, 10, &[LATENT_PLACEHOLDER], &meta, &bytes[..16], 0).is_err());
        // Non-finite element
        let mut nan_bytes = bytes.clone();
        nan_bytes[4..8].copy_from_slice(&f32::NAN.to_le_bytes());
        assert!(parse_latent_segment(0, 10, &[LATENT_PLACEHOLDER], &meta, &nan_bytes, 0).is_err());
    }
}
