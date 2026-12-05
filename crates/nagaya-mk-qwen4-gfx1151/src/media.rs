//! Per-token row metadata (`Segment::meta`) parsing, image/latent span validation, `HeldRows` cache,
//! and 3D M-RoPE position generation for `mk-qwen4-gfx1151`.
//!
//! Each record is 32 little-endian bytes (`docs/engine-abi.md`):
//! - `[0..4]`   `kind: u32` (`1` = image patch rows, `5` = latent embedding rows)
//! - `[4..8]`   `count: u32` (number of consecutive token positions covered by the span)
//! - `[8..16]`  `first: u64` (first sequence position of the span)
//! - `[16..32]` four `u32` words:
//!   - kind 1 (image): `[grid_t (= 1), grid_h, grid_w, 0]` in patches (`grid_h`, `grid_w` even, `(grid_h/2)*(grid_w/2) == count`)
//!   - kind 5 (latent): `[EMBD (= 2048), 0, 0, 0]`

use sha2::{Digest, Sha256};

use crate::spec::EMBD;
use crate::vision::{VIS_MAX_PATCHES, VIS_MERGE, VIS_PATCH_DIM};

/// Byte length of one metadata record.
pub const RECORD_BYTES: usize = 32;
/// Metadata record kind for image patch rows.
pub const IMAGE_KIND: u32 = 1;
/// Metadata record kind for latent / soft input embedding rows (`docs/engine-abi.md`).
pub const LATENT_KIND: u32 = 5;
/// Placeholder token ID expected at image positions (`<|image_pad|>`).
pub const IMAGE_PLACEHOLDER: u32 = 248_056;
/// Placeholder token ID expected at latent/soft positions (`pad_token_id` / `<|endoftext|>`).
pub const LATENT_PLACEHOLDER: u32 = 248_044;

/// Merged image-token grid `(rows, columns)` where `grid_h = 2 * rows` and `grid_w = 2 * columns`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ImageGrid {
    pub rows: u32,
    pub columns: u32,
}

impl ImageGrid {
    pub fn tokens(self) -> usize {
        (self.rows as usize) * (self.columns as usize)
    }

    pub fn patches(self) -> usize {
        self.tokens() * VIS_MERGE * VIS_MERGE
    }

    pub fn patch_h(self) -> u32 {
        self.rows * (VIS_MERGE as u32)
    }

    pub fn patch_w(self) -> u32 {
        self.columns * (VIS_MERGE as u32)
    }
}

/// A validated latent span row within a pass.
#[derive(Clone, Debug, PartialEq)]
pub struct LatentOverride {
    /// Row index inside the pass (`0..pass_tokens`).
    pub pass_row: u32,
    /// `EMBD` (`2048`) finite `f32` embedding values replacing `embed_tokens[placeholder]`.
    pub values: Vec<f32>,
}

/// A validated image span overlapping a pass, carrying the full image patches (for ViT / `HeldRows`)
/// and the sub-slice taken by this pass.
#[derive(Clone, Debug, PartialEq)]
pub struct ImageUse {
    /// Segment index within the pass (`0..segments.len()`).
    pub segment: usize,
    /// First token index of the image span within the pass (`0..pass_tokens`).
    pub pass_row_start: u32,
    /// First token index of this image span within its segment (`0..segment_len`).
    pub seg_row_start: u32,
    /// Slice of image tokens `[take_start..take_end]` consumed by this pass (`0 <= take_start < take_end <= grid.tokens()`).
    pub take_start: u32,
    pub take_end: u32,
    /// Merged image-token grid `(rows, columns)`.
    pub grid: ImageGrid,
    /// SHA-256 digest of the raw patch bytes for `HeldRows` cache lookup.
    pub hash: [u8; 32],
    /// Full patch values `[grid.patches() * VIS_PATCH_DIM]` f32 (finite).
    pub patches: Vec<f32>,
}

/// Device-resident image row slice inside scratch `"vis_rows"` to copy into `e_buf`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeviceRowSlice {
    pub pass_row_start: u32,
    pub count: u32,
}

/// Parsed media spans of one segment.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ParsedSegmentMedia {
    pub latent_rows: Vec<LatentOverride>,
    pub images: Vec<ImageUse>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SpanKind {
    Image(ImageGrid),
    Latent,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct RawSpan {
    kind: SpanKind,
    first: u64,
    count: u32,
}

impl RawSpan {
    fn row_bytes(self) -> usize {
        match self.kind {
            SpanKind::Image(g) => g.patches() * VIS_PATCH_DIM * 4,
            SpanKind::Latent => (self.count as usize) * (EMBD as usize) * 4,
        }
    }

    fn placeholder(self) -> u32 {
        match self.kind {
            SpanKind::Image(_) => IMAGE_PLACEHOLDER,
            SpanKind::Latent => LATENT_PLACEHOLDER,
        }
    }
}

/// Parse and validate `meta` + `rows` for one segment of `tokens` starting at `start`.
/// Supports both `IMAGE_KIND` (`1`) and `LATENT_KIND` (`5`), rejects bare `IMAGE_PLACEHOLDER` tokens
/// without an image record, and validates finiteness of all float inputs.
pub fn parse_segment_media(
    seg_index: usize,
    start: u64,
    tokens: &[u32],
    meta: &[u8],
    rows: &[u8],
    pass_row_base: u32,
) -> Result<ParsedSegmentMedia, String> {
    if meta.is_empty() {
        if !rows.is_empty() {
            return Err(format!(
                "segment {seg_index} carries {} row bytes with empty metadata; send a 32-byte record for each span",
                rows.len()
            ));
        }
        if let Some(pos) = tokens.iter().position(|&t| t == IMAGE_PLACEHOLDER) {
            return Err(format!(
                "segment {seg_index} position {} holds image placeholder {IMAGE_PLACEHOLDER} with no image media record",
                start + pos as u64
            ));
        }
        return Ok(ParsedSegmentMedia::default());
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
        let w0 = u32::from_le_bytes(chunk[16..20].try_into().unwrap());
        let w1 = u32::from_le_bytes(chunk[20..24].try_into().unwrap());
        let w2 = u32::from_le_bytes(chunk[24..28].try_into().unwrap());
        let w3 = u32::from_le_bytes(chunk[28..32].try_into().unwrap());

        let span_kind = match kind {
            LATENT_KIND => {
                if count == 0 {
                    return Err(format!(
                        "segment {seg_index} metadata record {rec_idx} has count 0; give at least one latent position"
                    ));
                }
                if w0 != EMBD {
                    return Err(format!(
                        "segment {seg_index} metadata record {rec_idx} has width {w0}, expected {EMBD}"
                    ));
                }
                if w1 != 0 || w2 != 0 || w3 != 0 {
                    return Err(format!(
                        "segment {seg_index} metadata record {rec_idx} has non-zero reserved words [{w1}, {w2}, {w3}]"
                    ));
                }
                SpanKind::Latent
            }
            IMAGE_KIND => {
                let (grid_t, grid_h, grid_w, pad) = (w0, w1, w2, w3);
                if grid_t != 1 || pad != 0 {
                    return Err(format!(
                        "segment {seg_index} metadata record {rec_idx}: image requires grid_t=1 and reserved=0, got grid_t={grid_t}, reserved={pad}"
                    ));
                }
                if grid_h == 0 || grid_w == 0 || !grid_h.is_multiple_of(2) || !grid_w.is_multiple_of(2) {
                    return Err(format!(
                        "segment {seg_index} metadata record {rec_idx}: image grid {grid_h}x{grid_w} must have positive even patch dimensions"
                    ));
                }
                let patches = (grid_h as usize).saturating_mul(grid_w as usize);
                if patches > VIS_MAX_PATCHES {
                    return Err(format!(
                        "segment {seg_index} metadata record {rec_idx}: image grid {grid_h}x{grid_w} ({patches} patches) exceeds maximum {VIS_MAX_PATCHES}"
                    ));
                }
                let grid = ImageGrid {
                    rows: grid_h / 2,
                    columns: grid_w / 2,
                };
                if count as usize != grid.tokens() {
                    return Err(format!(
                        "segment {seg_index} metadata record {rec_idx}: image grid {grid_h}x{grid_w} has {} tokens, but record count is {count}",
                        grid.tokens()
                    ));
                }
                SpanKind::Image(grid)
            }
            other => {
                return Err(format!(
                    "segment {seg_index} metadata record {rec_idx} has kind {other}; Qwen4 accepts kind {IMAGE_KIND} (image) and kind {LATENT_KIND} (latent)"
                ));
            }
        };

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
        spans.push(RawSpan {
            kind: span_kind,
            first,
            count,
        });
    }

    let want_bytes: usize = spans
        .iter()
        .try_fold(0usize, |acc, s| acc.checked_add(s.row_bytes()))
        .ok_or_else(|| format!("segment {seg_index}: media row byte length overflows usize"))?;
    if rows.len() != want_bytes {
        return Err(format!(
            "segment {seg_index} carries {} row bytes, expected {want_bytes}",
            rows.len()
        ));
    }

    let mut covered = vec![false; tokens.len()];
    let mut parsed = ParsedSegmentMedia::default();
    let mut byte_cursor = 0usize;

    for span in spans {
        let span_end = span.first + u64::from(span.count);
        let take_start = span.first.max(start);
        let take_end = span_end.min(seg_end);
        let placeholder = span.placeholder();
        for pos in take_start..take_end {
            let local_idx = (pos - start) as usize;
            if tokens[local_idx] != placeholder {
                return Err(format!(
                    "segment {seg_index} position {pos} holds token {}, expected placeholder {placeholder}",
                    tokens[local_idx]
                ));
            }
            covered[local_idx] = true;
        }
        let span_bytes = span.row_bytes();
        let raw_span = &rows[byte_cursor..byte_cursor + span_bytes];
        match span.kind {
            SpanKind::Latent => {
                let row_bytes = (EMBD as usize) * 4;
                for pos in take_start..take_end {
                    let local_idx = (pos - start) as usize;
                    let row_in_span = (pos - span.first) as usize;
                    let raw = &raw_span[row_in_span * row_bytes..(row_in_span + 1) * row_bytes];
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
                    parsed.latent_rows.push(LatentOverride {
                        pass_row: pass_row_base + local_idx as u32,
                        values,
                    });
                }
            }
            SpanKind::Image(grid) => {
                let mut patches = Vec::with_capacity(raw_span.len() / 4);
                for (i, b) in raw_span.as_chunks::<4>().0.iter().enumerate() {
                    let v = f32::from_le_bytes(*b);
                    if !v.is_finite() {
                        return Err(format!("segment {seg_index} image patch value {i} is not finite ({v})"));
                    }
                    patches.push(v);
                }
                let hash: [u8; 32] = Sha256::digest(raw_span).into();
                let local_start = (take_start - start) as u32;
                parsed.images.push(ImageUse {
                    segment: seg_index,
                    pass_row_start: pass_row_base + local_start,
                    seg_row_start: local_start,
                    take_start: (take_start - span.first) as u32,
                    take_end: (take_end - span.first) as u32,
                    grid,
                    hash,
                    patches,
                });
            }
        }
        byte_cursor += span_bytes;
    }

    if let Some(local_idx) = (0..tokens.len()).find(|&i| !covered[i] && tokens[i] == IMAGE_PLACEHOLDER) {
        return Err(format!(
            "segment {seg_index} position {} holds image placeholder {IMAGE_PLACEHOLDER} with no covering image record",
            start + local_idx as u64
        ));
    }

    Ok(parsed)
}

/// Convenience wrapper for latent-only tests.
pub fn parse_latent_segment(
    seg_index: usize,
    start: u64,
    tokens: &[u32],
    meta: &[u8],
    rows: &[u8],
    pass_row_base: u32,
) -> Result<Vec<LatentOverride>, String> {
    let parsed = parse_segment_media(seg_index, start, tokens, meta, rows, pass_row_base)?;
    if !parsed.images.is_empty() {
        return Err(format!(
            "segment {seg_index}: expected latent records only, found {} image record(s)",
            parsed.images.len()
        ));
    }
    Ok(parsed.latent_rows)
}

/// Compute 3D M-RoPE `[T, H, W]` coordinates for a segment of `len` tokens starting with `cursor`,
/// given the segment's sorted non-overlapping `images`, returning `(coords[len], next_cursor)`.
///
/// Matches `Qwen4MoeModel::get_rope_index`:
/// - Text / latent token: `(cursor, cursor, cursor)`, `cursor += 1`.
/// - Image token `idx` (`0..rows*cols`) of grid `(rows, cols)`:
///   `(start_cursor, start_cursor + idx / cols, start_cursor + idx % cols)`.
/// - When an image span finishes (`take_end == grid.tokens()`), `cursor` advances by `max(rows, cols)`.
///   If an image is split across chunked passes, `cursor` remains at `start_cursor` until the final chunk finishes,
///   keeping `mrope_cursor` invariant across arbitrary chunk splits and snapshot boundaries.
pub fn compute_mrope_positions(len: usize, start_cursor: u32, images: &[&ImageUse]) -> (Vec<[u32; 3]>, u32) {
    let mut coords = Vec::with_capacity(len);
    let mut cursor = start_cursor;
    let mut img_idx = 0usize;
    let mut i = 0usize;
    while i < len {
        if let Some(img) = images.get(img_idx)
            && i == img.seg_row_start as usize
        {
            let cols = img.grid.columns;
            let count = (img.take_end - img.take_start) as usize;
            for k in 0..count {
                let idx = img.take_start + k as u32;
                let r = idx / cols;
                let c = idx % cols;
                coords.push([cursor, cursor + r, cursor + c]);
            }
            if img.take_end as usize == img.grid.tokens() {
                cursor += img.grid.rows.max(img.grid.columns);
            }
            i += count;
            img_idx += 1;
            continue;
        }
        coords.push([cursor, cursor, cursor]);
        cursor += 1;
        i += 1;
    }
    (coords, cursor)
}

/// Cache key tracking which image currently occupies `VisionWorkspace::held_out`.
#[derive(Debug, Default)]
pub struct HeldRows {
    image: Option<(ImageGrid, [u8; 32])>,
    runs: u64,
}

impl HeldRows {
    /// Returns `true` if `held_out` already holds the ViT output for `(grid, hash)`.
    /// Otherwise updates the cache key, increments `runs`, and returns `false`.
    pub fn holds(&mut self, grid: ImageGrid, hash: [u8; 32]) -> bool {
        let key = Some((grid, hash));
        if self.image == key {
            return true;
        }
        self.image = key;
        self.runs += 1;
        false
    }

    pub fn forget(&mut self) {
        self.image = None;
    }

    pub fn runs(&self) -> u64 {
        self.runs
    }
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

    fn image_meta(first: u64, count: u32, grid_h: u32, grid_w: u32) -> Vec<u8> {
        let mut out = Vec::with_capacity(RECORD_BYTES);
        out.extend(IMAGE_KIND.to_le_bytes());
        out.extend(count.to_le_bytes());
        out.extend(first.to_le_bytes());
        out.extend(1u32.to_le_bytes());
        out.extend(grid_h.to_le_bytes());
        out.extend(grid_w.to_le_bytes());
        out.extend(0u32.to_le_bytes());
        out
    }

    #[test]
    fn parses_valid_latent_span_and_rejects_bad_kind_width_placeholder_and_nan() {
        let mut vals = vec![0.25f32; EMBD as usize];
        vals[7] = -1.5;
        let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let meta = latent_meta(3, 1, EMBD);
        let got = parse_latent_segment(0, 2, &[100, LATENT_PLACEHOLDER, 101], &meta, &bytes, 10).unwrap();
        assert_eq!(got.len(), 1);
        assert_eq!(got[0].pass_row, 11);
        assert_eq!(got[0].values, vals);

        let mut bad_kind = meta.clone();
        bad_kind[0..4].copy_from_slice(&9u32.to_le_bytes());
        assert!(parse_latent_segment(0, 2, &[100, LATENT_PLACEHOLDER], &bad_kind, &bytes, 0).is_err());

        let bad_w = latent_meta(3, 1, EMBD + 1);
        assert!(parse_latent_segment(0, 2, &[100, LATENT_PLACEHOLDER], &bad_w, &bytes, 0).is_err());

        assert!(parse_latent_segment(0, 2, &[100, 999], &meta, &bytes, 0).is_err());

        let mut nan_bytes = bytes.clone();
        nan_bytes[0..4].copy_from_slice(&f32::NAN.to_le_bytes());
        assert!(parse_latent_segment(0, 2, &[100, LATENT_PLACEHOLDER], &meta, &nan_bytes, 0).is_err());
    }

    #[test]
    fn parses_image_span_and_computes_split_invariant_3d_mrope_positions() {
        // 4 text + 6 image (grid_h=4, grid_w=6 -> 2x3 tokens, 24 patches) + 3 text = 13 tokens.
        let mut tokens = vec![248045, 846, 198, 248053];
        tokens.extend(std::iter::repeat_n(IMAGE_PLACEHOLDER, 6));
        tokens.extend([248054, 9707, 248046]);
        let meta = image_meta(4, 6, 4, 6);
        let rows = vec![0u8; 24 * VIS_PATCH_DIM * 4];

        // Whole pass.
        let whole = parse_segment_media(0, 0, &tokens, &meta, &rows, 0).unwrap();
        assert_eq!(whole.images.len(), 1);
        let imgs: Vec<&ImageUse> = whole.images.iter().collect();
        let (coords, cur) = compute_mrope_positions(tokens.len(), 0, &imgs);
        assert_eq!(cur, 10);
        let t: Vec<u32> = coords.iter().map(|c| c[0]).collect();
        let h: Vec<u32> = coords.iter().map(|c| c[1]).collect();
        let w: Vec<u32> = coords.iter().map(|c| c[2]).collect();
        assert_eq!(t, vec![0, 1, 2, 3, 4, 4, 4, 4, 4, 4, 7, 8, 9]);
        assert_eq!(h, vec![0, 1, 2, 3, 4, 4, 4, 5, 5, 5, 7, 8, 9]);
        assert_eq!(w, vec![0, 1, 2, 3, 4, 5, 6, 4, 5, 6, 7, 8, 9]);

        // Split right in the middle of the image (0..7 and 7..13).
        let p1 = parse_segment_media(0, 0, &tokens[..7], &meta, &rows, 0).unwrap();
        let p2 = parse_segment_media(0, 7, &tokens[7..], &meta, &rows, 0).unwrap();
        let (c1, cur1) = compute_mrope_positions(7, 0, &p1.images.iter().collect::<Vec<_>>());
        assert_eq!(cur1, 4, "cursor must stay at image start until image completes");
        let (c2, cur2) = compute_mrope_positions(6, cur1, &p2.images.iter().collect::<Vec<_>>());
        assert_eq!(cur2, 10);
        let combined: Vec<[u32; 3]> = c1.into_iter().chain(c2).collect();
        assert_eq!(combined, coords);

        // Bare IMAGE_PLACEHOLDER without meta must be refused.
        assert!(parse_segment_media(0, 0, &[10, IMAGE_PLACEHOLDER], &[], &[], 0).is_err());
    }

    #[test]
    fn held_rows_deduplicates_identical_split_image_passes() {
        let mut held = HeldRows::default();
        let g = ImageGrid { rows: 8, columns: 8 };
        let h1 = [1u8; 32];
        let h2 = [2u8; 32];
        assert!(!held.holds(g, h1));
        assert!(held.holds(g, h1));
        assert_eq!(held.runs(), 1);
        assert!(!held.holds(g, h2));
        assert_eq!(held.runs(), 2);
        held.forget();
        assert!(!held.holds(g, h2));
        assert_eq!(held.runs(), 3);
    }
}
