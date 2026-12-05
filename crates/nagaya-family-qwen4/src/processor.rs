//! Image processor rules for Qwen4 (`Qwen2VLImageProcessorFast`, `preprocessor_config.json`):
//! `smart_resize`, bicubic resampling, normalization (`mean = 0.5, std = 0.5`), and `2×2` merge-block patchification
//! with `temporal_patch_size = 2`.
//!
//! Shared between `nagaya-family-qwen4` (CPU media preparation) and `nagaya-mk-qwen4-gfx1151` (engine span validation
//! and host vision reference).

/// Side of one spatial patch in pixels (`patch_size = 16`).
pub const PATCH_PX: usize = 16;
/// Spatial merge factor per image token (`merge_size = 2`, so 1 token = `2×2` patches = `32×32` px).
pub const MERGE: usize = 2;
/// Temporal patch size (`temporal_patch_size = 2`; still images repeat their frame across both temporal taps).
pub const TEMPORAL_PATCH: usize = 2;
/// Pixel divisibility factor (`patch_size * merge_size = 32`).
pub const FACTOR: usize = PATCH_PX * MERGE;
/// Floats in one patch row (`3 * 2 * 16 * 16 = 1,536`).
pub const PATCH_VALUES: usize = 3 * TEMPORAL_PATCH * PATCH_PX * PATCH_PX;

/// Special vision token IDs (`config.json`).
pub const VISION_START_TOKEN: u32 = 248_053;
pub const VISION_END_TOKEN: u32 = 248_054;
pub const IMAGE_TOKEN: u32 = 248_056;

/// Minimum resized pixel count (`preprocessor_config.json`: `shortest_edge = 65_536 = 256 × 256`, 64 image tokens).
pub const MIN_PIXELS: usize = 65_536;
/// Maximum resized pixel count (**Proposed**: `1_048_576 = 1024 × 1024`, 1,024 image tokens / 4,096 patches).
/// Measured on `gfx1151`: `1024 × 1024` ViT + 256-token prefill completes in ~4.1 s (`< MAX_QUANTUM_MS = 10_000`),
/// while larger images downscale cleanly via `smart_resize` and ViT device workspace stays at 98 MiB.
pub const MAX_PIXELS: usize = 1_048_576;
/// Maximum aspect ratio (`smart_resize` rejects images with `max(h, w) / min(h, w) > 200`).
pub const MAX_ASPECT_RATIO: f64 = 200.0;
/// Maximum merged image tokens per image (`MAX_PIXELS / (FACTOR * FACTOR) = 4,096`).
pub const MAX_TOKENS: usize = MAX_PIXELS / (FACTOR * FACTOR);
/// Maximum spatial patches per image (`MAX_TOKENS * MERGE * MERGE = 16,384`).
pub const MAX_PATCHES: usize = MAX_TOKENS * MERGE * MERGE;

/// Merged image-token grid `(rows, columns)` where each token covers `32 × 32` pixels (`2 × 2` patches).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Grid {
    pub rows: usize,
    pub columns: usize,
}

impl Grid {
    /// Number of `<|image_pad|>` placeholder tokens and vision-merger output rows.
    pub fn tokens(self) -> usize {
        self.rows * self.columns
    }

    /// Number of `16 × 16` patches fed to the ViT (`4 * tokens()`).
    pub fn patches(self) -> usize {
        self.tokens() * MERGE * MERGE
    }

    /// Patch grid height (`2 * rows`).
    pub fn patch_h(self) -> usize {
        self.rows * MERGE
    }

    /// Patch grid width (`2 * columns`).
    pub fn patch_w(self) -> usize {
        self.columns * MERGE
    }

    /// `[grid_t, grid_h, grid_w]` written into a 32-byte media record.
    pub fn meta_grid(self) -> [u32; 3] {
        [1, self.patch_h() as u32, self.patch_w() as u32]
    }
}

/// Compute resized `(height, width)` divisible by `FACTOR` (`32`) inside `[MIN_PIXELS, MAX_PIXELS]`,
/// following `Qwen2VLImageProcessor.smart_resize`.
pub fn smart_resize(height: usize, width: usize) -> Result<(usize, usize), String> {
    if height == 0 || width == 0 {
        return Err(format!("image dimensions must be positive; got {width} x {height} px"));
    }
    let aspect = (height.max(width) as f64) / (height.min(width) as f64);
    if aspect > MAX_ASPECT_RATIO {
        return Err(format!(
            "image aspect ratio {aspect:.1} exceeds maximum {MAX_ASPECT_RATIO:.0} ({width} x {height} px)"
        ));
    }
    let factor = FACTOR as f64;
    let mut h_bar = ((height as f64 / factor).round_ties_even() as usize).max(1) * FACTOR;
    let mut w_bar = ((width as f64 / factor).round_ties_even() as usize).max(1) * FACTOR;
    if h_bar * w_bar > MAX_PIXELS {
        let beta = ((height as f64 * width as f64) / MAX_PIXELS as f64).sqrt();
        h_bar = (((height as f64 / beta / factor).floor() as usize).max(1)) * FACTOR;
        w_bar = (((width as f64 / beta / factor).floor() as usize).max(1)) * FACTOR;
    } else if h_bar * w_bar < MIN_PIXELS {
        let beta = (MIN_PIXELS as f64 / (height as f64 * width as f64)).sqrt();
        h_bar = ((height as f64 * beta / factor).ceil() as usize) * FACTOR;
        w_bar = ((width as f64 * beta / factor).ceil() as usize) * FACTOR;
    }
    Ok((h_bar, w_bar))
}

/// Merged token grid of an image with dimensions `(width, height)` px.
pub fn grid(width: usize, height: usize) -> Result<Grid, String> {
    let (h_bar, w_bar) = smart_resize(height, width)?;
    Ok(Grid {
        rows: h_bar / FACTOR,
        columns: w_bar / FACTOR,
    })
}

/// Composite RGBA pixels onto an opaque white background (opaque pixels `a == 255` are unchanged).
pub fn rgba_to_rgb(rgba: &[u8], width: usize, height: usize) -> Vec<u8> {
    assert_eq!(rgba.len(), width * height * 4);
    let mut out = Vec::with_capacity(width * height * 3);
    for px in rgba.as_chunks::<4>().0 {
        let a = u32::from(px[3]);
        if a == 255 {
            out.extend_from_slice(&px[..3]);
        } else {
            let inv = 255 - a;
            for &c in &px[..3] {
                out.push(((u32::from(c) * a + 255 * inv + 127) / 255) as u8);
            }
        }
    }
    out
}

/// Keys bicubic kernel (`a = -0.5`, matching Pillow `Resampling.BICUBIC` and torchvision `bicubic`).
fn bicubic_weight(x: f64) -> f64 {
    let ax = x.abs();
    if ax < 1.0 {
        (1.5 * ax - 2.5) * ax * ax + 1.0
    } else if ax < 2.0 {
        ((-0.5 * ax + 2.5) * ax - 4.0) * ax + 2.0
    } else {
        0.0
    }
}

struct AxisCoeffs {
    bounds: Vec<(usize, usize)>,
    weights: Vec<f64>,
    stride: usize,
}

fn build_bicubic_axis(src_len: usize, dst_len: usize) -> AxisCoeffs {
    let scale = src_len as f64 / dst_len as f64;
    let filter_scale = scale.max(1.0);
    let support = 2.0 * filter_scale;
    let ksize = (support.ceil() as usize) * 2 + 1;
    let mut bounds = Vec::with_capacity(dst_len);
    let mut weights = vec![0.0f64; dst_len * ksize];
    let inv_scale = 1.0 / filter_scale;

    for y in 0..dst_len {
        let center = (y as f64 + 0.5) * scale;
        let xmin = ((center - support + 0.5).floor() as isize).max(0) as usize;
        let xmax = ((center + support + 0.5).floor() as isize).min(src_len as isize) as usize;
        let count = xmax.saturating_sub(xmin);
        bounds.push((xmin, count));
        let row = &mut weights[y * ksize..y * ksize + count];
        let mut sum = 0.0f64;
        for (i, slot) in row.iter_mut().enumerate() {
            let dist = ((xmin + i) as f64 + 0.5 - center) * inv_scale;
            let w = bicubic_weight(dist);
            *slot = w;
            sum += w;
        }
        if sum != 0.0 {
            let inv = 1.0 / sum;
            for w in row.iter_mut() {
                *w *= inv;
            }
        }
    }
    AxisCoeffs {
        bounds,
        weights,
        stride: ksize,
    }
}

/// Separable antialiased bicubic resize of row-major RGB `u8` `[src_h, src_w, 3]` -> `[dst_h, dst_w, 3]`.
pub fn resize_bicubic_rgb(rgb: &[u8], src_w: usize, src_h: usize, dst_w: usize, dst_h: usize) -> Vec<u8> {
    assert_eq!(rgb.len(), src_w * src_h * 3);
    if src_w == dst_w && src_h == dst_h {
        return rgb.to_vec();
    }
    // Horizontal pass into f64 intermediate [src_h, dst_w, 3].
    let x_coeffs = build_bicubic_axis(src_w, dst_w);
    let mut tmp = vec![0.0f64; src_h * dst_w * 3];
    for y in 0..src_h {
        let srow = &rgb[y * src_w * 3..(y + 1) * src_w * 3];
        let drow = &mut tmp[y * dst_w * 3..(y + 1) * dst_w * 3];
        for x in 0..dst_w {
            let (xmin, count) = x_coeffs.bounds[x];
            let ws = &x_coeffs.weights[x * x_coeffs.stride..x * x_coeffs.stride + count];
            let mut acc = [0.0f64; 3];
            for (i, &w) in ws.iter().enumerate() {
                let p = (xmin + i) * 3;
                acc[0] += f64::from(srow[p]) * w;
                acc[1] += f64::from(srow[p + 1]) * w;
                acc[2] += f64::from(srow[p + 2]) * w;
            }
            let d = x * 3;
            drow[d] = acc[0];
            drow[d + 1] = acc[1];
            drow[d + 2] = acc[2];
        }
    }
    // Vertical pass into u8 [dst_h, dst_w, 3].
    let y_coeffs = build_bicubic_axis(src_h, dst_h);
    let mut out = vec![0u8; dst_h * dst_w * 3];
    for y in 0..dst_h {
        let (ymin, count) = y_coeffs.bounds[y];
        let ws = &y_coeffs.weights[y * y_coeffs.stride..y * y_coeffs.stride + count];
        let drow = &mut out[y * dst_w * 3..(y + 1) * dst_w * 3];
        for x in 0..dst_w {
            let mut acc = [0.0f64; 3];
            for (i, &w) in ws.iter().enumerate() {
                let p = ((ymin + i) * dst_w + x) * 3;
                acc[0] += tmp[p] * w;
                acc[1] += tmp[p + 1] * w;
                acc[2] += tmp[p + 2] * w;
            }
            let d = x * 3;
            drow[d] = acc[0].round().clamp(0.0, 255.0) as u8;
            drow[d + 1] = acc[1].round().clamp(0.0, 255.0) as u8;
            drow[d + 2] = acc[2].round().clamp(0.0, 255.0) as u8;
        }
    }
    out
}

/// Normalize `(px / 255.0 - 0.5) / 0.5` and pack RGB `[h, w, 3]` (already multiples of `FACTOR`) into
/// `[grid.patches(), PATCH_VALUES]` f32 in `Qwen2VLImageProcessor.patchify` layout:
/// `[rows, cols, merge_h, merge_w, channel(3), temporal(2), patch_h(16), patch_w(16)]`.
pub fn pack_patches_from_resized_rgb(rgb: &[u8], width: usize, height: usize) -> (Grid, Vec<f32>) {
    assert!(
        height.is_multiple_of(FACTOR) && width.is_multiple_of(FACTOR) && height > 0 && width > 0,
        "resized dimensions {width}x{height} must be positive multiples of {FACTOR}"
    );
    assert_eq!(rgb.len(), width * height * 3);
    let g = Grid {
        rows: height / FACTOR,
        columns: width / FACTOR,
    };
    let mut out = Vec::with_capacity(g.patches() * PATCH_VALUES);
    let norm = |v: u8| ((f32::from(v) / 255.0) - 0.5) / 0.5;
    for tr in 0..g.rows {
        for tc in 0..g.columns {
            for my in 0..MERGE {
                for mx in 0..MERGE {
                    let y0 = (tr * MERGE + my) * PATCH_PX;
                    let x0 = (tc * MERGE + mx) * PATCH_PX;
                    for c in 0..3 {
                        for _t in 0..TEMPORAL_PATCH {
                            for py in 0..PATCH_PX {
                                let row_base = ((y0 + py) * width + x0) * 3 + c;
                                for px in 0..PATCH_PX {
                                    out.push(norm(rgb[row_base + px * 3]));
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    (g, out)
}

/// Full Qwen4 image preprocessing: `smart_resize` -> bicubic resample -> normalize -> patchify.
pub fn patch_rows(rgb: &[u8], width: usize, height: usize) -> Result<(Grid, Vec<f32>), String> {
    if rgb.len() != width.saturating_mul(height).saturating_mul(3) {
        return Err(format!(
            "RGB buffer has {} bytes, expected {} for {width} x {height}",
            rgb.len(),
            width * height * 3
        ));
    }
    let (dst_h, dst_w) = smart_resize(height, width)?;
    let resized = resize_bicubic_rgb(rgb, width, height, dst_w, dst_h);
    Ok(pack_patches_from_resized_rgb(&resized, dst_w, dst_h))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smart_resize_respects_factor_bounds_and_aspect_ratio() {
        assert_eq!(smart_resize(256, 256).unwrap(), (256, 256));
        assert_eq!(smart_resize(512, 768).unwrap(), (512, 768));
        // Below MIN_PIXELS (65536) upscales cleanly.
        let (h, w) = smart_resize(64, 96).unwrap();
        assert!(h % FACTOR == 0 && w % FACTOR == 0);
        assert!(h * w >= MIN_PIXELS && h * w <= MAX_PIXELS);
        // Above MAX_PIXELS downscales cleanly.
        let (h, w) = smart_resize(3000, 4000).unwrap();
        assert!(h % FACTOR == 0 && w % FACTOR == 0);
        assert!(h * w <= MAX_PIXELS);
        // Extreme aspect ratio is rejected.
        assert!(smart_resize(10, 3000).is_err());
        assert!(smart_resize(0, 256).is_err());
    }

    #[test]
    fn patch_rows_packs_temporal_duplicates_and_exact_normalization() {
        let mut rgb = vec![0u8; 256 * 256 * 3];
        for y in 0..256 {
            for x in 0..256 {
                let p = (y * 256 + x) * 3;
                rgb[p] = ((y * 7 + x * 13 + 17) % 256) as u8;
                rgb[p + 1] = ((y * 19 + x * 5 + 43) % 256) as u8;
                rgb[p + 2] = ((y * 3 + x * 29 + 91) % 256) as u8;
            }
        }
        let (g, rows) = patch_rows(&rgb, 256, 256).unwrap();
        assert_eq!(g, Grid { rows: 8, columns: 8 });
        assert_eq!(g.tokens(), 64);
        assert_eq!(g.patches(), 256);
        assert_eq!(rows.len(), 256 * PATCH_VALUES);
        // Temporal tap 0 and tap 1 of channel 0 in patch 0 must be identical.
        assert_eq!(&rows[0..256], &rows[256..512]);
        // Pixel (0, 0) channel 0 is 17 -> (17/255 - 0.5)/0.5.
        let want0 = (17.0f32 / 255.0 - 0.5) / 0.5;
        assert!((rows[0] - want0).abs() < 1e-6);
    }
}
