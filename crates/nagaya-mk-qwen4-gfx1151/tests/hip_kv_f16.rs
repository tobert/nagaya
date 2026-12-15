//! GPU check that the f16 K and V cells (`QWEN4_KV_F16=1`) give the bits of their host model:
//! - the prep stage rounds each value as `formats::f32_to_f16_rne` (to nearest even, f16 subnormals kept), for every
//!   finite f16 value, every midpoint between two f16 values and its neighbours, and values past the f16 range
//!   (which `formats::kv_f16` refuses and the stage traps on);
//! - the attend stage widens each of the 65,536 f16 codes as `formats::f16_to_f32`;
//! - `op_attn_prep` stores in its f16 cells exactly the rounding of the values that it stores in its f32 cells, at the
//!   places of `formats::kv_f16_position` (lane order within a head row; prefill and decode shapes, two grid sizes);
//! - `op_attn_attend` on f16 cells gives the same bits as on f32 cells that hold the widened values (one token and
//!   several tokens, dense and sparse selections, two grid sizes).
//!
//! Needs a free `gfx1151` GPU (`nagaya.service` stopped). No checkpoint. Run with `--test-threads=1`.

#![cfg(feature = "hip")]

use nagaya_mk_qwen4_gfx1151::formats::{f16_to_f32, f32_to_f16_rne, kv_f16, kv_f16_position};
use nagaya_mk_qwen4_gfx1151::{kv_f16_attend_device_check, kv_f16_convert_device_check, kv_f16_prep_device_check};

const CELL: usize = 1024;

fn xorshift(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    x.wrapping_mul(0x2545_f491_4f6c_dd1d)
}

/// A value in -1..1 times 2^(-20..=8): mixed sign and magnitude, some in the f16 subnormal range.
fn value(state: &mut u64) -> f32 {
    let r = xorshift(state);
    let u = ((r >> 11) as f64 / (1u64 << 53) as f64) as f32 * 2.0 - 1.0;
    u * 2.0f32.powi((r % 29) as i32 - 20)
}

fn is_nan_f16(bits: u16) -> bool {
    bits & 0x7C00 == 0x7C00 && bits & 0x3FF != 0
}

/// Device rounding of `x` must be the host rounding, bit for bit (any NaN for a NaN).
fn check_rounding(x: &[f32]) {
    for chunk in x.chunks(65_536) {
        let (bits, _) = kv_f16_convert_device_check(chunk).expect("convert check");
        for (&v, &got) in chunk.iter().zip(&bits) {
            let want = f32_to_f16_rne(v);
            if v.is_nan() {
                assert!(is_nan_f16(got), "NaN rounds to {got:#06x}");
            } else {
                assert_eq!(
                    got,
                    want,
                    "device rounds {v:e} ({:#010x}) to {got:#06x}, host to {want:#06x}",
                    v.to_bits()
                );
            }
            // The stage traps exactly where the host model refuses.
            assert_eq!(kv_f16(v).is_err(), got & 0x7C00 == 0x7C00, "{v:e}");
        }
    }
}

#[test]
fn f16_cell_conversions_match_host_model_bits() {
    // Every finite f16 value, both signs: exact.
    let exact: Vec<f32> = (0u16..=0xFFFF)
        .filter(|h| h & 0x7C00 != 0x7C00)
        .map(f16_to_f32)
        .collect();
    check_rounding(&exact);
    // Each midpoint between two positive f16 values, and the f32 values on both sides of it; negated too.
    let mut ties = Vec::new();
    for h in 0u16..0x7C00 {
        let mid = if h == 0x7BFF {
            65520.0
        } else {
            (f16_to_f32(h) + f16_to_f32(h + 1)) / 2.0
        };
        for v in [mid, mid.next_up(), mid.next_down()] {
            ties.push(v);
            ties.push(-v);
        }
    }
    check_rounding(&ties);
    // Past the range, and special values.
    check_rounding(&[
        65504.0,
        65519.996,
        65520.0,
        -65520.0,
        70000.0,
        1.0e30,
        f32::MAX,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        f32::MIN_POSITIVE,
        -f32::MIN_POSITIVE,
        1.0e-45,
        0.0,
        -0.0,
    ]);
    // Random values of all magnitudes.
    let mut state = 0x1234_5678_9abc_def1u64;
    let random: Vec<f32> = (0..65_536)
        .map(|_| f32::from_bits(xorshift(&mut state) as u32))
        .collect();
    check_rounding(&random);

    // Widening: every f16 code.
    let (_, wide) = kv_f16_convert_device_check(&[]).expect("convert check");
    for code in 0u16..=0xFFFF {
        let got = wide[usize::from(code)];
        if is_nan_f16(code) {
            assert!(
                f32::from_bits(got).is_nan(),
                "f16 NaN {code:#06x} widens to {got:#010x}"
            );
        } else {
            assert_eq!(got, f16_to_f32(code).to_bits(), "f16 {code:#06x}");
        }
    }
}

#[test]
fn prep_stage_f16_cells_are_the_rounded_f32_cells() {
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let gamma: Vec<f32> = (0..256).map(|_| 0.5 + value(&mut state).abs().min(1.0)).collect();
    let inv_freq: Vec<f32> = (0..32).map(|i| 1.0 / 1.0e7f32.powf(2.0 * i as f32 / 64.0)).collect();
    // (t, p0): a prefill of 37 tokens after 5, a decode step at 4,000, a full pass of 256 tokens.
    for (t, p0) in [(37usize, 5u32), (1, 4000), (256, 0)] {
        let k: Vec<f32> = (0..t * 512).map(|_| value(&mut state)).collect();
        let v: Vec<f32> = (0..t * 512).map(|_| value(&mut state)).collect();
        for grid in [7, 80] {
            let (c32, c16) = kv_f16_prep_device_check(p0, &k, &v, &gamma, &inv_freq, grid).expect("prep check");
            assert_eq!(c32.len(), (p0 as usize + t) * CELL);
            let mut subnormal = 0usize;
            for (i, &x) in c32.iter().enumerate() {
                // Value e of head row r (256 values) sits at position kv_f16_position(e) of that row.
                let h = c16[i / 256 * 256 + kv_f16_position(i % 256)];
                if i < p0 as usize * CELL {
                    assert_eq!((x, h), (0.0, 0), "cell value {i} before p0 was written");
                    continue;
                }
                let want = kv_f16(x).unwrap_or_else(|e| panic!("cell value {i} = {x:e}: {e}"));
                assert_eq!(
                    h, want,
                    "t={t} p0={p0} grid={grid}: cell value {i}: f32 {x:e}, f16 {h:#06x}"
                );
                subnormal += usize::from(h & 0x7C00 == 0 && h & 0x3FF != 0);
            }
            // V values are copied: those in the subnormal range must reach the cells, so the check covers them.
            assert!(subnormal > 0, "t={t}: no f16 subnormal cell value was tested");
            // The f32 cells hold the K and V that the f32 path computed: V is a plain copy.
            for tok in 0..t {
                let cell = &c32[(p0 as usize + tok) * CELL..(p0 as usize + tok + 1) * CELL];
                assert_eq!(&cell[512..], &v[tok * 512..(tok + 1) * 512], "V of token {tok}");
            }
        }
    }
}

#[test]
fn attend_stage_on_f16_cells_equals_attend_on_widened_f32_cells() {
    let mut state = 0x0bad_5eed_1234_5678u64;
    let cells = 3000usize;
    let c16: Vec<u16> = (0..cells * CELL)
        .map(|_| f32_to_f16_rne(value(&mut state) / 16.0))
        .collect();
    // The f32 cells hold the widened f16 values in natural order; the f16 cells keep each head row in lane order.
    let c32: Vec<f32> = (0..c16.len())
        .map(|i| f16_to_f32(c16[i / 256 * 256 + kv_f16_position(i % 256)]))
        .collect();
    let max_sel = 2051u32;
    for t in [1usize, 5] {
        let q: Vec<f32> = (0..t * 4096).map(|_| value(&mut state) / 16.0).collect();
        let gate: Vec<f32> = (0..t * 4096).map(|_| value(&mut state) / 16.0).collect();
        // Dense causal selections for the last t positions, then sparse ones (every third cell, shuffled order).
        for sparse in [false, true] {
            let mut sel = vec![-1i32; t * max_sel as usize];
            let mut count = vec![0u32; t];
            for tok in 0..t {
                let pos = cells - t + tok;
                let chosen: Vec<i32> = if sparse {
                    let mut c: Vec<i32> = (0..=pos as i32).filter(|c| c % 3 == tok as i32 % 3).collect();
                    c.truncate(max_sel as usize);
                    c.reverse();
                    c
                } else {
                    (pos as i32 + 1 - max_sel as i32..=pos as i32).collect()
                };
                count[tok] = chosen.len() as u32;
                sel[tok * max_sel as usize..tok * max_sel as usize + chosen.len()].copy_from_slice(&chosen);
            }
            for grid in [7, 80] {
                let (o32, o16) = kv_f16_attend_device_check(&c32, &c16, &q, &gate, &sel, &count, max_sel, grid)
                    .expect("attend check");
                assert!(
                    o32.iter().all(|x| x.is_finite()),
                    "t={t}: f32 attend wrote a non-finite value"
                );
                for (i, (a, b)) in o32.iter().zip(&o16).enumerate() {
                    assert_eq!(
                        a.to_bits(),
                        b.to_bits(),
                        "t={t} sparse={sparse} grid={grid}: output {i}: f32 cells {a:e}, f16 cells {b:e}"
                    );
                }
            }
        }
    }
}
