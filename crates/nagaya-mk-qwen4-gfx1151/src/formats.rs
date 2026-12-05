//! FP8 (`F8_E4M3`) and `BF16` weight expansion for `Qwen/Qwen4-35B-A3B-FP8`.
//!
//! Two FP8 layouts appear in the checkpoint:
//! 1. `[128, 128]` block-scaled `F8_E4M3` linear matrices (routed MoE experts), paired with
//!    an `F32` `weight_scale_inv` tensor of shape `[ceil(rows/128), ceil(cols/128)]`.
//! 2. Scalar-scaled `F8_E4M3` PLE n-gram embedding shards (`[1_250_028, 128]`), paired with a single `BF16`
//!    `weight_scale` tensor.
//!
//! Any E4M3 NaN code (`0x7F`, `0xFF`) or non-finite scale is refused (spec 8.5).

use std::fmt;

/// Block edge for `[128, 128]` block-wise FP8 weight scales (`config.quantization_config.weight_block_size`).
pub const FP8_BLOCK: usize = 128;

/// Errors raised while expanding FP8 weights.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FormatError {
    /// E4M3FN NaN bit pattern (`0x7F` or `0xFF`).
    E4m3Nan(u8),
    /// Scale or expanded output is NaN or infinite.
    NonFiniteScale,
    /// Matrix dimensions overflow `usize`.
    DimensionOverflow,
    /// Slice length does not match matrix/block dimensions.
    Length {
        what: &'static str,
        got: usize,
        want: usize,
    },
}

impl fmt::Display for FormatError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::E4m3Nan(c) => write!(
                f,
                "E4M3 code 0x{c:02x} is NaN; the checkpoint is damaged or not Qwen4 FP8. Re-download the affected shard."
            ),
            Self::NonFiniteScale => write!(
                f,
                "FP8 scale or expanded value is NaN or infinite; cannot expand weights deterministically."
            ),
            Self::DimensionOverflow => write!(f, "FP8 matrix dimensions overflow usize; cannot compute element count."),
            Self::Length { what, got, want } => write!(f, "length of {what} is {got}, expected {want}."),
        }
    }
}

impl std::error::Error for FormatError {}

/// Decode one OCP FP8 E4M3FN byte (4 exponent bits, bias 7, 3 mantissa bits, no infinity) to exact `f32`.
/// Maximum magnitude is 448 (`0x7E`). Codes `0x7F` and `0xFF` are NaN and return an error.
pub fn decode_e4m3(code: u8) -> Result<f32, FormatError> {
    if code & 0x7F == 0x7F {
        return Err(FormatError::E4m3Nan(code));
    }
    let exponent = i32::from((code >> 3) & 0xF);
    let mantissa = f32::from(code & 7);
    let magnitude = if exponent == 0 {
        mantissa * pow2(-9)
    } else {
        (8.0 + mantissa) * pow2(exponent - 10)
    };
    Ok(if code & 0x80 == 0 { magnitude } else { -magnitude })
}

fn pow2(exponent: i32) -> f32 {
    f32::from_bits(((exponent + 127) as u32) << 23)
}

/// Convert raw `BF16` bits to exact `f32`.
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

/// Round `f32` to `BF16` bits using round-to-nearest ties-to-even.
pub fn f32_to_bf16(value: f32) -> u16 {
    let bits = value.to_bits();
    ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16) as u16
}

/// Expand a `[rows, cols]` `F8_E4M3` matrix with `[ceil(rows/128), ceil(cols/128)]` `weight_scale_inv` (`f32`)
/// into row-major `f32`: `out[r, c] = decode_e4m3(weights[r, c]) * scales_inv[r/128, c/128]`.
pub fn expand_fp8_block_f32(
    weights: &[u8],
    scales_inv: &[f32],
    rows: usize,
    cols: usize,
    out: &mut [f32],
) -> Result<(), FormatError> {
    let elems = rows.checked_mul(cols).ok_or(FormatError::DimensionOverflow)?;
    check_len("FP8 weights", weights.len(), elems)?;
    check_len("output buffer", out.len(), elems)?;
    let scale_rows = rows.div_ceil(FP8_BLOCK);
    let scale_cols = cols.div_ceil(FP8_BLOCK);
    check_len("weight_scale_inv", scales_inv.len(), scale_rows * scale_cols)?;

    for &s in scales_inv {
        if !s.is_finite() {
            return Err(FormatError::NonFiniteScale);
        }
    }

    for r in 0..rows {
        let sr = r / FP8_BLOCK;
        let row_off = r * cols;
        for c in 0..cols {
            let sc = c / FP8_BLOCK;
            let scale = scales_inv[sr * scale_cols + sc];
            let val = decode_e4m3(weights[row_off + c])? * scale;
            if !val.is_finite() {
                return Err(FormatError::NonFiniteScale);
            }
            out[row_off + c] = val;
        }
    }
    Ok(())
}

/// Compile-time lookup table mapping every OCP FP8 E4M3FN byte to `f32` (`f32::NAN` for `0x7F`/`0xFF`).
const E4M3_LUT: [f32; 256] = {
    let mut table = [0.0f32; 256];
    let mut c = 0usize;
    while c < 256 {
        let code = c as u8;
        if code & 0x7F == 0x7F {
            table[c] = f32::NAN;
        } else {
            let exp = ((code >> 3) & 0xF) as i32;
            let mant = (code & 7) as f32;
            let mag = if exp == 0 {
                mant * f32::from_bits(((-9 + 127) as u32) << 23)
            } else {
                (8.0 + mant) * f32::from_bits(((exp - 10 + 127) as u32) << 23)
            };
            table[c] = if code & 0x80 == 0 { mag } else { -mag };
        }
        c += 1;
    }
    table
};

/// Expand one scalar-scaled `F8_E4M3` PLE n-gram embedding row into `f32`:
/// `out[i] = decode_e4m3(codes[i]) * bf16_to_f32(weight_scale_bf16)`.
pub fn expand_ple_fp8_row_f32(codes: &[u8], weight_scale_bf16: u16, out: &mut [f32]) -> Result<(), FormatError> {
    check_len("PLE output row", out.len(), codes.len())?;
    let scale = bf16_to_f32(weight_scale_bf16);
    if !scale.is_finite() {
        return Err(FormatError::NonFiniteScale);
    }
    for (dst, &code) in out.iter_mut().zip(codes) {
        let base = E4M3_LUT[usize::from(code)];
        if base.is_nan() {
            return Err(FormatError::E4m3Nan(code));
        }
        let val = base * scale;
        if !val.is_finite() {
            return Err(FormatError::NonFiniteScale);
        }
        *dst = val;
    }
    Ok(())
}

fn check_len(what: &'static str, got: usize, want: usize) -> Result<(), FormatError> {
    if got == want {
        Ok(())
    } else {
        Err(FormatError::Length { what, got, want })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_e4m3_handles_zero_subnormal_normal_max_and_rejects_nan() {
        assert_eq!(decode_e4m3(0x00).unwrap(), 0.0);
        assert_eq!(decode_e4m3(0x80).unwrap().to_bits(), (-0.0f32).to_bits());
        // Smallest positive subnormal: 1 * 2^-9
        assert_eq!(decode_e4m3(0x01).unwrap(), 2.0f32.powi(-9));
        // 1.0: sign=0, exp=7 (0b0111), mant=0 => 0x38
        assert_eq!(decode_e4m3(0x38).unwrap(), 1.0);
        // -1.5: sign=1, exp=7, mant=4 => 0xBC
        assert_eq!(decode_e4m3(0xBC).unwrap(), -1.5);
        // Max finite: 0x7E = 448.0
        assert_eq!(decode_e4m3(0x7E).unwrap(), 448.0);
        assert_eq!(decode_e4m3(0xFE).unwrap(), -448.0);
        assert_eq!(decode_e4m3(0x7F), Err(FormatError::E4m3Nan(0x7F)));
        assert_eq!(decode_e4m3(0xFF), Err(FormatError::E4m3Nan(0xFF)));
    }

    #[test]
    fn expand_fp8_block_applies_128x128_scales() {
        // 129 x 129 matrix => 2 x 2 scale blocks.
        let rows = 129;
        let cols = 129;
        let weights = vec![0x38u8; rows * cols]; // all 1.0
        let scales = [1.0f32, 2.0, 3.0, 4.0];
        let mut out = vec![0.0f32; rows * cols];
        expand_fp8_block_f32(&weights, &scales, rows, cols, &mut out).unwrap();
        assert_eq!(out[0], 1.0);
        assert_eq!(out[127], 1.0);
        assert_eq!(out[128], 2.0);
        assert_eq!(out[128 * cols], 3.0);
        assert_eq!(out[128 * cols + 128], 4.0);
    }

    #[test]
    fn expand_fp8_rejects_non_finite_scale_and_bad_lengths() {
        let weights = [0x38u8; 4];
        let mut out = [0.0f32; 4];
        assert_eq!(
            expand_fp8_block_f32(&weights, &[f32::NAN], 2, 2, &mut out),
            Err(FormatError::NonFiniteScale)
        );
        assert_eq!(
            expand_fp8_block_f32(&weights, &[f32::INFINITY], 2, 2, &mut out),
            Err(FormatError::NonFiniteScale)
        );
        assert!(matches!(
            expand_fp8_block_f32(&weights, &[1.0, 2.0], 2, 2, &mut out),
            Err(FormatError::Length { .. })
        ));
    }

    #[test]
    fn expand_ple_row_scales_by_bf16() {
        let codes = [0x38u8, 0xBC, 0x00]; // 1.0, -1.5, 0.0
        let scale_bf16 = f32_to_bf16(0.25);
        let mut out = [0.0f32; 3];
        expand_ple_fp8_row_f32(&codes, scale_bf16, &mut out).unwrap();
        assert_eq!(out, [0.25, -0.375, 0.0]);
    }

    #[test]
    fn e4m3_lut_matches_decode_e4m3_for_all_256_bytes() {
        for c in 0u8..=255 {
            match decode_e4m3(c) {
                Ok(v) => assert_eq!(E4M3_LUT[usize::from(c)].to_bits(), v.to_bits(), "byte 0x{c:02x}"),
                Err(_) => assert!(E4M3_LUT[usize::from(c)].is_nan(), "byte 0x{c:02x}"),
            }
        }
    }
}
