//! FP8 (`F8_E4M3`) and `BF16` weight expansion for `Qwen/Qwen4-35B-A3B-FP8`.
//!
//! Two FP8 layouts appear in the checkpoint:
//! 1. `[128, 128]` block-scaled `F8_E4M3` linear matrices (routed MoE experts), paired with
//!    an `F32` `weight_scale_inv` tensor of shape `[ceil(rows/128), ceil(cols/128)]`.
//! 2. Scalar-scaled `F8_E4M3` PLE n-gram embedding shards (`[1_250_028, 128]`), paired with a single `BF16`
//!    `weight_scale` tensor.
//!
//! Any E4M3 NaN code (`0x7F`, `0xFF`) or non-finite scale is refused (spec 8.5).
//!
//! The loader can also make 8-bit copies of the BF16 `lm_head`: E4M3 with one f32 scale per `[128, 128]` block for
//! MTP draft logits (`quantize_bf16_rows128_e4m3`), and, with `QWEN4_HEAD8=1`, the `int8 g128` format for all logits:
//! symmetric int8 codes with one f16 scale per row and per group of 128 columns (`quantize_bf16_int8_g128`).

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
    /// An int8 group scale is negative, NaN or above the largest finite f16 (65504).
    ScaleRange,
    /// A value to quantize is NaN or infinite.
    NonFiniteValue,
    /// A K or V value of the attention cache rounds past the f16 range (`|x| >= 65520`), or is NaN or infinite.
    KvRange,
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
            Self::NonFiniteValue => write!(
                f,
                "a weight to quantize to E4M3 is NaN or infinite; the checkpoint is damaged. Re-download the affected shard."
            ),
            Self::KvRange => write!(
                f,
                "a K or V value of the attention cache is NaN, infinite or at least 65520 in magnitude, past the range \
                 of the f16 cache (QWEN4_KV_F16=1); the f16 cache cannot hold it. Run with QWEN4_KV_F16=0."
            ),
            Self::DimensionOverflow => write!(f, "FP8 matrix dimensions overflow usize; cannot compute element count."),
            Self::ScaleRange => write!(
                f,
                "an int8 group scale is outside the f16 range 0..=65504; the weights are too large for the int8 g128 \
                 format. Keep this tensor in BF16."
            ),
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

/// Largest finite E4M3FN magnitude (code `0x7E`).
pub const E4M3_MAX: f32 = 448.0;

/// Round a finite `f32` to the nearest E4M3FN code, ties to the even code. Magnitudes at or above 448 saturate to
/// `0x7E` (448); the sign bit is kept, so `-0.0` gives `0x80`. NaN and infinity return an error.
pub fn encode_e4m3_rne(value: f32) -> Result<u8, FormatError> {
    if !value.is_finite() {
        return Err(FormatError::NonFiniteValue);
    }
    let sign = if value.is_sign_negative() { 0x80u8 } else { 0 };
    let a = value.abs();
    let mag = if a >= E4M3_MAX {
        0x7E
    } else if a < pow2(-6) {
        // Subnormal range: a step of 2^-9. `a * 512` is exact; a result of 8 is the smallest normal code 0x08.
        (a * 512.0).round_ties_even() as u8
    } else {
        // Normal range: round the 23-bit f32 mantissa to 3 bits, ties to even. A carry moves into the exponent.
        let bits = a.to_bits();
        let r = (bits + 0x7_FFFF + ((bits >> 20) & 1)) >> 20;
        let exponent = (r >> 3) as i32 - 127;
        let code = ((exponent + 7) << 3) as u32 | (r & 7);
        code.min(0x7E) as u8
    };
    Ok(sign | mag)
}

/// Scale of one `[128, 128]` block for E4M3 quantization with largest magnitude `amax`: `amax / 448`, so the
/// largest weight of the block encodes to `+/-448`. An all-zero block gets `1.0` (its codes are all zero).
pub fn e4m3_block_scale(amax: f32) -> f32 {
    if amax > 0.0 { amax / E4M3_MAX } else { 1.0 }
}

fn check_rows128(src: &[u8], cols: usize, scales: &[f32]) -> Result<(), FormatError> {
    if !cols.is_multiple_of(FP8_BLOCK) {
        return Err(FormatError::Length {
            what: "BF16 columns (a multiple of 128)",
            got: cols,
            want: cols.next_multiple_of(FP8_BLOCK),
        });
    }
    let elems = FP8_BLOCK.checked_mul(cols).ok_or(FormatError::DimensionOverflow)?;
    check_len("BF16 rows128 bytes", src.len(), 2 * elems)?;
    check_len("E4M3 block scales", scales.len(), cols / FP8_BLOCK)
}

/// Scales of 128 rows of a row-major BF16 matrix (`src` holds `[128, cols]` little-endian BF16, `cols % 128 == 0`):
/// `scales[kb] = e4m3_block_scale(max |w|)` over the block of columns `kb * 128 .. kb * 128 + 128`.
pub fn bf16_rows128_e4m3_scales(src: &[u8], cols: usize, scales: &mut [f32]) -> Result<(), FormatError> {
    check_rows128(src, cols, scales)?;
    let mut amax = vec![0.0f32; cols / FP8_BLOCK];
    for row in src.chunks_exact(2 * cols) {
        for (c, b) in row.as_chunks::<2>().0.iter().enumerate() {
            let w = bf16_to_f32(u16::from_le_bytes(*b));
            if !w.is_finite() {
                return Err(FormatError::NonFiniteValue);
            }
            let m = &mut amax[c / FP8_BLOCK];
            *m = m.max(w.abs());
        }
    }
    for (s, m) in scales.iter_mut().zip(amax) {
        *s = e4m3_block_scale(m);
    }
    Ok(())
}

/// Quantize 128 rows of a row-major BF16 matrix (`src` holds `[128, cols]` little-endian BF16, `cols % 128 == 0`)
/// to row-major E4M3 `codes` (`[128, cols]`) and `scales` (`[cols / 128]`, from `bf16_rows128_e4m3_scales`):
/// `codes[r, c] = encode_e4m3_rne(w[r, c] / scales[c / 128])`, so `w ~= decode_e4m3(code) * scale`.
pub fn quantize_bf16_rows128_e4m3(
    src: &[u8],
    cols: usize,
    codes: &mut [u8],
    scales: &mut [f32],
) -> Result<(), FormatError> {
    bf16_rows128_e4m3_scales(src, cols, scales)?;
    check_len("E4M3 codes", codes.len(), FP8_BLOCK * cols)?;
    for (c, (b, code)) in src.as_chunks::<2>().0.iter().zip(codes.iter_mut()).enumerate() {
        let w = bf16_to_f32(u16::from_le_bytes(*b));
        *code = encode_e4m3_rne(w / scales[(c % cols) / FP8_BLOCK])?;
    }
    Ok(())
}

/// Columns of one int8 group: each row has one scale for each 128 columns.
pub const INT8_GROUP: usize = 128;

/// Largest int8 code magnitude of the symmetric int8 format (codes `-127..=127`; `-128` is never formed).
pub const INT8_MAX: f32 = 127.0;

/// Convert IEEE binary16 bits to the exact `f32` value (every f16 value, subnormals included, is an f32 value).
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = u32::from((bits >> 10) & 0x1F);
    let man = u32::from(bits & 0x3FF);
    let mag = match exp {
        // Subnormal: man * 2^-24, exact in f32.
        0 => return f32::from_bits(sign | (man as f32 * pow2(-24)).to_bits()),
        0x1F => 0x7F80_0000 | (man << 13),
        _ => ((exp + 112) << 23) | (man << 13),
    };
    f32::from_bits(sign | mag)
}

/// Round `value` to IEEE binary16 bits, to nearest with ties to even, as the device converts (`v_cvt_f16_f32` in the
/// default mode). Values that round past 65504 (`|value| >= 65520`) give infinity, f16 subnormals are kept, and NaN
/// gives a quiet NaN.
pub fn f32_to_f16_rne(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let man = bits & 0x7F_FFFF;
    if exp == 0xFF {
        return sign | 0x7C00 | if man != 0 { 0x200 | (man >> 13) as u16 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7C00;
    }
    // Keep `shift` low bits of the 24-bit significand `m`, and round on the bits that go.
    let round = |m: u32, shift: u32| -> u32 {
        let kept = m >> shift;
        let rest = m & ((1 << shift) - 1);
        let half = 1 << (shift - 1);
        kept + u32::from(rest > half || (rest == half && kept & 1 == 1))
    };
    if e <= 0 {
        // f16 subnormal (step 2^-24) or zero. A carry into 0x0400 gives the smallest normal value, as it should.
        if e < -10 {
            return sign;
        }
        return sign | round(man | 0x80_0000, (14 - e) as u32) as u16;
    }
    // Normal: a carry out of the 10-bit mantissa moves into the exponent, and from 0x7BFF to infinity.
    sign | round(((e as u32) << 23) | man, 13) as u16
}

/// One value of the f16 attention cache (`QWEN4_KV_F16=1`): `f32_to_f16_rne(value)`, or `KvRange` when the result is
/// not finite (`|value| >= 65520`, infinity or NaN). The cache never holds a clamped or infinite value (spec 8.5).
pub fn kv_f16(value: f32) -> Result<u16, FormatError> {
    let bits = f32_to_f16_rne(value);
    if bits & 0x7C00 == 0x7C00 {
        return Err(FormatError::KvRange);
    }
    Ok(bits)
}

/// Values in one head row of the attention cache (`QSA_HEAD_DIM`).
pub const KV_HEAD_ROW: usize = 256;

/// Position of value `e` (`0..256`) of a K or V head row in the f16 cache (`QWEN4_KV_F16=1`). The device keeps a head
/// row in lane order: lane `l` of a 32-lane wave holds values `l + 32 j` (`j = 0..7`) at positions `8 l + j`, so it
/// reads or writes them with one 16-byte access. The f32 cache keeps natural order (position `e`).
pub const fn kv_f16_position(e: usize) -> usize {
    assert!(e < KV_HEAD_ROW, "a head row holds 256 values");
    (e % 32) * 8 + e / 32
}

/// Smallest IEEE binary16 value at or above the finite `value` (`0 <= value <= 65504`), as bits. A value beyond that
/// range (negative, NaN, or above the largest finite f16) returns `ScaleRange`.
pub fn f16_ceil(value: f32) -> Result<u16, FormatError> {
    if !(0.0..=65504.0).contains(&value) {
        return Err(FormatError::ScaleRange);
    }
    if value < pow2(-14) {
        // Subnormal range: a step of 2^-24. `value * 2^24` is exact; a result of 1024 is the smallest normal 0x0400.
        return Ok((value * pow2(24)).ceil() as u16);
    }
    // Normal range: round the 23-bit f32 mantissa up to 10 bits. A carry moves into the exponent.
    let bits = value.to_bits();
    let r = (bits + 0x1FFF) >> 13;
    let exponent = (r >> 10) as i32 - 127;
    Ok((((exponent + 15) as u32) << 10 | (r & 0x3FF)) as u16)
}

/// Scale of one int8 group with largest magnitude `amax`, as f16 bits: `amax / 127` rounded up to an f16 value, so
/// that the largest weight encodes to `+/-127` and no code needs a clamp. An all-zero group gets `1.0`. An `amax`
/// that is not a magnitude (NaN, infinite, negative), or one so small that `amax / 127` is zero in f32, returns
/// `ScaleRange`: a zero scale would divide by zero in the quantizer.
pub fn int8_g128_scale(amax: f32) -> Result<u16, FormatError> {
    if amax == 0.0 {
        return Ok(0x3C00);
    }
    if !(amax > 0.0 && amax.is_finite()) {
        return Err(FormatError::ScaleRange);
    }
    match f16_ceil(amax / INT8_MAX)? {
        0 => Err(FormatError::ScaleRange),
        bits => Ok(bits),
    }
}

/// Quantize rows of a row-major BF16 matrix (`src` holds `[rows, cols]` little-endian BF16, `cols % 128 == 0`) to
/// symmetric int8 with one f16 scale per row and per group of 128 columns (format `int8 g128`):
/// `scales[r, g] = int8_g128_scale(max |w[r, g*128 .. g*128+128]|)` (`[rows, cols / 128]` f16 bits) and
/// `codes[r, c] = round_ties_even(w[r, c] / f32(scales[r, c / 128]))` as `i8` bits (`[rows, cols]`), so
/// `w ~= code * scale` with an error of at most half a scale.
pub fn quantize_bf16_int8_g128(
    src: &[u8],
    cols: usize,
    codes: &mut [u8],
    scales: &mut [u16],
) -> Result<(), FormatError> {
    if cols == 0 || !cols.is_multiple_of(INT8_GROUP) {
        return Err(FormatError::Length {
            what: "BF16 columns (a multiple of 128)",
            got: cols,
            want: cols.next_multiple_of(INT8_GROUP),
        });
    }
    let rows = src.len() / (2 * cols);
    check_len("BF16 int8 source bytes", src.len(), 2 * rows * cols)?;
    check_len("int8 codes", codes.len(), rows * cols)?;
    check_len("int8 f16 scales", scales.len(), rows * cols / INT8_GROUP)?;
    let groups = src
        .as_chunks::<{ 2 * INT8_GROUP }>()
        .0
        .iter()
        .zip(codes.as_chunks_mut::<INT8_GROUP>().0)
        .zip(scales);
    for ((group, out), scale) in groups {
        let mut w = [0.0f32; INT8_GROUP];
        for (v, b) in w.iter_mut().zip(group.as_chunks::<2>().0) {
            *v = bf16_to_f32(u16::from_le_bytes(*b));
            if !v.is_finite() {
                return Err(FormatError::NonFiniteValue);
            }
        }
        let amax = w.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        *scale = int8_g128_scale(amax)?;
        let s = f16_to_f32(*scale);
        for (code, v) in out.iter_mut().zip(w) {
            // |v / s| <= 127 by the scale rule; the clamp only guards the f32 rounding of `amax / 127`.
            *code = (v / s).round_ties_even().clamp(-INT8_MAX, INT8_MAX) as i8 as u8;
        }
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
    fn f32_to_f16_rne_rounds_each_f16_interval_to_nearest_even() {
        for h in 0u16..0x7C00 {
            let x = f16_to_f32(h);
            assert_eq!(f32_to_f16_rne(x), h, "f16 {h:#06x} is exact");
            assert_eq!(f32_to_f16_rne(-x), h | 0x8000, "-f16 {h:#06x} is exact");
            // The midpoint to the next f16 value is exact in f32. Above 0x7BFF the next step is 2^16 (infinity).
            let mid = if h == 0x7BFF {
                65520.0
            } else {
                (x + f16_to_f32(h + 1)) / 2.0
            };
            let even = if h & 1 == 0 { h } else { h + 1 };
            assert_eq!(f32_to_f16_rne(mid), even, "tie above {h:#06x} goes to even");
            assert_eq!(f32_to_f16_rne(mid.next_up()), h + 1, "above the tie of {h:#06x}");
            assert_eq!(f32_to_f16_rne(mid.next_down()), h, "below the tie of {h:#06x}");
            assert_eq!(f32_to_f16_rne(-mid.next_up()), (h + 1) | 0x8000);
        }
        assert_eq!(f32_to_f16_rne(65520.0), 0x7C00);
        assert_eq!(f32_to_f16_rne(-1.0e9), 0xFC00);
        assert_eq!(f32_to_f16_rne(f32::INFINITY), 0x7C00);
        assert_eq!(f32_to_f16_rne(f32::MIN_POSITIVE), 0);
        assert_eq!(f32_to_f16_rne(-f32::MIN_POSITIVE), 0x8000);
        assert!(f16_to_f32(f32_to_f16_rne(f32::NAN)).is_nan());
    }

    #[test]
    fn kv_f16_positions_are_lane_order_and_a_permutation() {
        assert_eq!(kv_f16_position(0), 0);
        assert_eq!(kv_f16_position(32), 1, "lane 0, second value");
        assert_eq!(kv_f16_position(1), 8, "lane 1, first value");
        assert_eq!(kv_f16_position(255), 255);
        assert_eq!(kv_f16_position(33), 9);
        let mut seen = [false; KV_HEAD_ROW];
        for e in 0..KV_HEAD_ROW {
            seen[kv_f16_position(e)] = true;
        }
        assert!(seen.iter().all(|&s| s));
    }

    #[test]
    fn kv_f16_refuses_a_value_that_rounds_past_the_f16_range() {
        assert_eq!(kv_f16(65504.0), Ok(0x7BFF));
        assert_eq!(kv_f16(65519.996), Ok(0x7BFF));
        assert_eq!(kv_f16(-65519.996), Ok(0xFBFF));
        assert_eq!(kv_f16(1.0), Ok(0x3C00));
        assert_eq!(kv_f16(-0.0), Ok(0x8000));
        assert_eq!(kv_f16(65520.0), Err(FormatError::KvRange));
        assert_eq!(kv_f16(-65520.0), Err(FormatError::KvRange));
        assert_eq!(kv_f16(f32::INFINITY), Err(FormatError::KvRange));
        assert_eq!(kv_f16(f32::NAN), Err(FormatError::KvRange));
    }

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

    /// Brute-force reference: the finite E4M3FN code nearest to `v`, ties to the even code, saturating at 448.
    fn nearest_e4m3(v: f32) -> u8 {
        let sign = if v.is_sign_negative() { 0x80u8 } else { 0 };
        let a = f64::from(v.abs());
        let mut best = 0u8;
        let mut best_d = f64::INFINITY;
        for c in 0u8..=0x7E {
            let d = (f64::from(decode_e4m3(c).unwrap()) - a).abs();
            if d < best_d || (d == best_d && c % 2 == 0) {
                best = c;
                best_d = d;
            }
        }
        sign | best
    }

    /// Deterministic xorshift64* stream for property tests.
    fn xorshift(state: &mut u64) -> u64 {
        let mut x = *state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        *state = x;
        x.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    #[test]
    fn encode_e4m3_rne_matches_nearest_even_reference_at_codes_midpoints_and_random_values() {
        let mut probes = Vec::new();
        for c in 0u8..=0x7E {
            let v = decode_e4m3(c).unwrap();
            probes.extend([v, v.next_up(), v.next_down()]);
            if c < 0x7E {
                // The midpoint to the next code is exact in f32 (E4M3 has 3 mantissa bits).
                let mid = (v + decode_e4m3(c + 1).unwrap()) / 2.0;
                probes.extend([mid, mid.next_up(), mid.next_down()]);
            }
        }
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        for _ in 0..200_000 {
            // Log-uniform magnitudes from 2^-14 to 2^10, both signs.
            let r = xorshift(&mut state);
            let e = (r % 24) as i32 - 14;
            let m = 1.0 + ((r >> 8) % (1 << 23)) as f32 / (1u32 << 23) as f32;
            probes.push(m * 2.0f32.powi(e));
        }
        probes.extend([0.0, 1e-30, 447.9, 448.0, 448.1, 464.0, 1e6, f32::MAX]);
        for v in probes {
            for x in [v, -v] {
                assert_eq!(
                    encode_e4m3_rne(x).unwrap(),
                    nearest_e4m3(x),
                    "value {x:e} (bits 0x{:08x})",
                    x.to_bits()
                );
            }
        }
    }

    #[test]
    fn encode_e4m3_rne_round_trips_every_code_and_rejects_non_finite() {
        for c in 0u8..=255 {
            if c & 0x7F == 0x7F {
                continue;
            }
            assert_eq!(encode_e4m3_rne(decode_e4m3(c).unwrap()).unwrap(), c, "code 0x{c:02x}");
        }
        // Ties go to the even code: 1.0625 lies halfway between 1.0 (0x38) and 1.125 (0x39).
        assert_eq!(encode_e4m3_rne(1.0625).unwrap(), 0x38);
        // 1.1875 lies halfway between 1.125 (0x39) and 1.25 (0x3A).
        assert_eq!(encode_e4m3_rne(1.1875).unwrap(), 0x3A);
        assert_eq!(encode_e4m3_rne(1e9).unwrap(), 0x7E);
        assert_eq!(encode_e4m3_rne(-1e9).unwrap(), 0xFE);
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert_eq!(encode_e4m3_rne(bad), Err(FormatError::NonFiniteValue));
        }
    }

    #[test]
    fn e4m3_block_scale_maps_amax_to_448_and_zero_blocks_to_one() {
        assert_eq!(e4m3_block_scale(448.0), 1.0);
        assert_eq!(e4m3_block_scale(0.5), 0.5 / 448.0);
        assert_eq!(e4m3_block_scale(0.0), 1.0);
    }

    /// `[128, cols]` BF16 test matrix with a different magnitude in each 128-column block and both signs.
    fn test_rows128(cols: usize, seed: u64) -> (Vec<u8>, Vec<f32>) {
        let mut state = seed;
        let mut bytes = Vec::with_capacity(128 * cols * 2);
        let mut vals = Vec::with_capacity(128 * cols);
        for _ in 0..128 {
            for c in 0..cols {
                let r = xorshift(&mut state);
                let mag = 2.0f32.powi((c / 128) as i32 * 3 - 6);
                let u = ((r >> 11) as f64 / (1u64 << 53) as f64) as f32 * 2.0 - 1.0;
                let bits = f32_to_bf16(u * mag);
                bytes.extend_from_slice(&bits.to_le_bytes());
                vals.push(bf16_to_f32(bits));
            }
        }
        (bytes, vals)
    }

    #[test]
    fn quantize_rows128_uses_one_amax_scale_per_block_and_nearest_codes() {
        let cols = 384;
        let (src, vals) = test_rows128(cols, 7);
        let mut codes = vec![0u8; 128 * cols];
        let mut scales = vec![0.0f32; cols / 128];
        quantize_bf16_rows128_e4m3(&src, cols, &mut codes, &mut scales).unwrap();
        let mut only = vec![0.0f32; cols / 128];
        bf16_rows128_e4m3_scales(&src, cols, &mut only).unwrap();
        for kb in 0..cols / 128 {
            let amax = (0..128)
                .flat_map(|r| (0..128).map(move |c| (r, kb * 128 + c)))
                .map(|(r, c)| vals[r * cols + c].abs())
                .fold(0.0f32, f32::max);
            assert_eq!(scales[kb], amax / 448.0, "block {kb}");
            assert_eq!(only[kb].to_bits(), scales[kb].to_bits(), "block {kb}");
        }
        let mut saturated = 0usize;
        for r in 0..128 {
            for c in 0..cols {
                let w = vals[r * cols + c];
                let s = scales[c / 128];
                let code = codes[r * cols + c];
                assert_eq!(code, nearest_e4m3(w / s), "row {r} col {c}");
                // Error at most half a step: 1/16 of the value for normals, 2^-10 * s for subnormals.
                let back = decode_e4m3(code).unwrap() * s;
                let bound = (w.abs() / 16.0).max(2.0f32.powi(-10) * s) * 1.0001;
                assert!((back - w).abs() <= bound, "row {r} col {c}: {w} -> {back}");
                saturated += usize::from(code & 0x7F == 0x7E);
            }
        }
        // The largest weight of each block encodes to +/-448.
        assert!(saturated >= cols / 128, "only {saturated} codes at +/-448");
    }

    #[test]
    fn quantize_rows128_zero_block_and_errors() {
        let cols = 128;
        let src = vec![0u8; 128 * cols * 2];
        let mut codes = vec![0xAAu8; 128 * cols];
        let mut scales = vec![0.0f32; 1];
        quantize_bf16_rows128_e4m3(&src, cols, &mut codes, &mut scales).unwrap();
        assert_eq!(scales, [1.0]);
        assert!(codes.iter().all(|&c| c == 0));

        let mut bad = src.clone();
        bad[2 * 77..2 * 77 + 2].copy_from_slice(&0x7FC0u16.to_le_bytes()); // BF16 NaN
        assert_eq!(
            quantize_bf16_rows128_e4m3(&bad, cols, &mut codes, &mut scales),
            Err(FormatError::NonFiniteValue)
        );
        assert_eq!(
            bf16_rows128_e4m3_scales(&bad, cols, &mut scales),
            Err(FormatError::NonFiniteValue)
        );
        assert!(matches!(
            quantize_bf16_rows128_e4m3(&src[..100], cols, &mut codes, &mut scales),
            Err(FormatError::Length { .. })
        ));
        assert!(matches!(
            quantize_bf16_rows128_e4m3(&src, cols, &mut codes[..10], &mut scales),
            Err(FormatError::Length { .. })
        ));
        assert!(matches!(
            bf16_rows128_e4m3_scales(&src, cols, &mut [0.0f32; 2]),
            Err(FormatError::Length { .. })
        ));
    }

    /// Exact value of IEEE binary16 bits, from the definition (f64 holds every f16 value).
    fn f16_reference(bits: u16) -> f64 {
        let sign = if bits & 0x8000 != 0 { -1.0 } else { 1.0 };
        let exp = i32::from((bits >> 10) & 0x1F);
        let man = f64::from(bits & 0x3FF);
        match exp {
            0 => sign * man * 2f64.powi(-24),
            0x1F if man == 0.0 => sign * f64::INFINITY,
            0x1F => f64::NAN,
            _ => sign * (1.0 + man / 1024.0) * 2f64.powi(exp - 15),
        }
    }

    #[test]
    fn f16_to_f32_is_exact_for_every_code() {
        for bits in 0u16..=u16::MAX {
            let want = f16_reference(bits);
            let got = f16_to_f32(bits);
            if want.is_nan() {
                assert!(got.is_nan(), "f16 {bits:#06x}");
            } else {
                assert_eq!(f64::from(got), want, "f16 {bits:#06x}");
                assert_eq!(got.is_sign_negative(), bits & 0x8000 != 0, "sign of f16 {bits:#06x}");
            }
        }
    }

    #[test]
    fn f16_ceil_gives_the_smallest_f16_at_or_above_the_value() {
        let mut probes = vec![0.0f32, f32::from_bits(1), 65504.0];
        for bits in 1u16..0x7C00 {
            let v = f16_to_f32(bits);
            probes.extend([v, v.next_up(), v.next_down()].into_iter().filter(|&p| p <= 65504.0));
        }
        let mut state = 0x1234_5678_9abc_def0u64;
        for _ in 0..100_000 {
            let r = xorshift(&mut state);
            // Uniform exponent in 2^-30 .. 2^16, uniform mantissa.
            let v = f32::from_bits((((r >> 40) % 46 + 97) as u32) << 23 | (r as u32 & 0x7F_FFFF));
            if v <= 65504.0 {
                probes.push(v);
            }
        }
        for v in probes {
            let up = f16_ceil(v).unwrap_or_else(|e| panic!("{v:e}: {e}"));
            assert!(up < 0x7C00, "{v:e} -> {up:#06x} is not finite");
            assert!(f64::from(f16_to_f32(up)) >= f64::from(v), "{v:e} -> {up:#06x}");
            if up > 0 {
                assert!(
                    f16_reference(up - 1) < f64::from(v),
                    "{v:e} -> {up:#06x} is not the smallest"
                );
            } else {
                assert_eq!(v, 0.0);
            }
        }
        assert_eq!(f16_ceil(65504.5), Err(FormatError::ScaleRange));
        assert_eq!(f16_ceil(-1.0), Err(FormatError::ScaleRange));
        assert_eq!(f16_ceil(f32::NAN), Err(FormatError::ScaleRange));
    }

    #[test]
    fn int8_g128_scale_is_amax_over_127_rounded_up_to_f16() {
        // lm_head of the checkpoint: group amax from 1.575e-2 to 0.383 (scales in the f16 normal range).
        for amax in [0.015_75f32, 0.051_27, 0.382_8, 1.0, 3.0e-6] {
            let s = int8_g128_scale(amax).unwrap();
            assert_eq!(s, f16_ceil(amax / 127.0).unwrap());
            let q = (amax / f16_to_f32(s)).round_ties_even();
            if s >= 0x0400 {
                // The largest weight encodes to 127.
                assert_eq!(q, 127.0, "amax {amax}");
            } else {
                // A subnormal scale is coarser, but the largest weight still never needs more than 127.
                assert!(q > 0.0 && q <= 127.0, "amax {amax}: {q}");
            }
        }
        assert_eq!(f16_to_f32(int8_g128_scale(0.0).unwrap()), 1.0);
        assert_eq!(int8_g128_scale(1.0e7), Err(FormatError::ScaleRange));
        // No silent scale for an input that is not a magnitude, or for one too small to give a scale above zero.
        assert_eq!(int8_g128_scale(f32::NAN), Err(FormatError::ScaleRange));
        assert_eq!(int8_g128_scale(f32::INFINITY), Err(FormatError::ScaleRange));
        assert_eq!(int8_g128_scale(-1.0), Err(FormatError::ScaleRange));
        assert_eq!(int8_g128_scale(1.0e-44), Err(FormatError::ScaleRange));
        assert_eq!(int8_g128_scale(-0.0), Ok(0x3C00));
    }

    #[test]
    fn quantize_int8_g128_uses_one_f16_scale_per_row_and_128_columns() {
        let (rows, cols) = (3usize, 384usize);
        let mut state = 11u64;
        let mut src = Vec::new();
        let mut vals = Vec::new();
        for r in 0..rows {
            for c in 0..cols {
                let u = ((xorshift(&mut state) >> 11) as f64 / (1u64 << 53) as f64) as f32 * 2.0 - 1.0;
                // A different magnitude in each row and group; row 1 group 2 is all zero.
                let mag = if r == 1 && c / 128 == 2 {
                    0.0
                } else {
                    2.0f32.powi((c / 128) as i32 * 2 - r as i32 - 5)
                };
                let bits = f32_to_bf16(u * mag);
                src.extend_from_slice(&bits.to_le_bytes());
                vals.push(bf16_to_f32(bits));
            }
        }
        let mut codes = vec![0xAAu8; rows * cols];
        let mut scales = vec![0u16; rows * cols / 128];
        quantize_bf16_int8_g128(&src, cols, &mut codes, &mut scales).unwrap();
        for r in 0..rows {
            for g in 0..cols / 128 {
                let group = &vals[r * cols + g * 128..r * cols + g * 128 + 128];
                let amax = group.iter().fold(0.0f32, |m, v| m.max(v.abs()));
                let s16 = scales[r * (cols / 128) + g];
                assert_eq!(s16, int8_g128_scale(amax).unwrap(), "row {r} group {g}");
                let s = f16_to_f32(s16);
                let mut peak = 0i32;
                for (i, &w) in group.iter().enumerate() {
                    let q = codes[r * cols + g * 128 + i] as i8;
                    assert_eq!(f32::from(q), (w / s).round_ties_even(), "row {r} col {}", g * 128 + i);
                    assert!(q != i8::MIN);
                    // Error at most half a step.
                    assert!(
                        (f32::from(q) * s - w).abs() <= 0.5 * s * 1.0001,
                        "row {r} col {}",
                        g * 128 + i
                    );
                    peak = peak.max(i32::from(q).abs());
                }
                assert_eq!(peak, if amax > 0.0 { 127 } else { 0 }, "row {r} group {g}");
            }
        }
        assert_eq!(f16_to_f32(scales[5]), 1.0, "the all-zero group gets scale 1");

        let mut bad = src.clone();
        bad[2 * 77..2 * 77 + 2].copy_from_slice(&0x7FC0u16.to_le_bytes()); // BF16 NaN
        assert_eq!(
            quantize_bf16_int8_g128(&bad, cols, &mut codes, &mut scales),
            Err(FormatError::NonFiniteValue)
        );
        assert!(matches!(
            quantize_bf16_int8_g128(&src[..100], cols, &mut codes, &mut scales),
            Err(FormatError::Length { .. })
        ));
        assert!(matches!(
            quantize_bf16_int8_g128(&src, cols, &mut codes[..10], &mut scales),
            Err(FormatError::Length { .. })
        ));
        assert!(matches!(
            quantize_bf16_int8_g128(&src, cols, &mut codes, &mut scales[..2]),
            Err(FormatError::Length { .. })
        ));
        assert!(matches!(
            quantize_bf16_int8_g128(&src[..2 * 100], 100, &mut codes[..100], &mut scales[..1]),
            Err(FormatError::Length { .. })
        ));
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
