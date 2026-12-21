//! Host gate of the MXFP8 repack of a dense weight: the codes and the scales that `repack_mxfp8_from_bf16` puts in the
//! items are those of the host reference `quant::quantize_mxfp8_ue8m0`, at the place of the layout that
//! `mm_item_partials` reads under `MK_DENSE_MXFP8`.

use nagaya_mk_cuda::repack::{COLUMN_TILE, DenseFormat, K_WARPS, MatmulShape, repack_mxfp8_from_bf16};
use nagaya_mk_inkling2_sm121::quant::quantize_mxfp8_ue8m0;

/// Seeded `bf16` weights with blocks of many magnitudes, zero blocks and values past the range of `e4m3`.
fn weights(n: usize, k: usize) -> Vec<u8> {
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut out = Vec::with_capacity(n * k * 2);
    for row in 0..n {
        for i in 0..k {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let block = (row * k + i) / 32;
            let v = if block % 11 == 3 {
                0.0
            } else {
                let unit = (state >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0;
                (unit * 2f64.powi((block % 23) as i32 - 12)) as f32
            };
            out.extend_from_slice(&((v.to_bits() >> 16) as u16).to_le_bytes());
        }
    }
    out
}

#[test]
fn the_mxfp8_repack_holds_the_codes_and_scales_of_the_host_reference() {
    for (n, k) in [(32usize, 2304usize), (16, 3072), (48, 4608)] {
        let shape = MatmulShape::new(n, k).unwrap();
        let bf16 = weights(n, k);
        let packed = repack_mxfp8_from_bf16(&bf16, &shape).unwrap();
        let item_bytes = shape.item_bytes_for(DenseFormat::Mxfp8);
        let steps_per_warp = shape.kt / 32 / K_WARPS;
        for row in 0..n {
            let values: Vec<f32> = bf16[row * k * 2..(row + 1) * k * 2]
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| f32::from_bits(u32::from(u16::from_le_bytes(*b)) << 16))
                .collect();
            let want = quantize_mxfp8_ue8m0(&values).unwrap();
            let (tile, r) = (row / COLUMN_TILE, row % COLUMN_TILE);
            let (g, half) = (r % 8, r / 8);
            for kk in 0..k {
                let (slice, within) = (kk / shape.kt, kk % shape.kt);
                let item = &packed[(tile * shape.slices() + slice) * item_bytes..][..item_bytes];
                let (step, word, byte) = (within / 32, (within % 32) / 4, within % 4);
                let (t, reg) = (word % 4, half + 2 * (word / 4));
                let code = item[step * 512 + (g * 4 + t) * 16 + reg * 4 + byte];
                assert_eq!(code, want.codes[kk], "{n}x{k}: the code of row {row}, column {kk}");
                if kk % 32 == 0 {
                    let (warp, j) = (step / steps_per_warp, step % steps_per_warp);
                    let scale = item[COLUMN_TILE * shape.kt + (warp * 16 + g * 2 + half) * 4 + j];
                    assert_eq!(
                        scale,
                        want.scales[kk / 32],
                        "{n}x{k}: the scale of row {row}, block {}",
                        kk / 32
                    );
                }
            }
        }
    }
}

/// A slice of 1,152 values is not a multiple of 256 (8 warps of steps of 32): the repack refuses it, and the op traps
/// on it in the MXFP8 cubins.
#[test]
fn the_mxfp8_repack_refuses_a_slice_that_the_warps_do_not_cut() {
    let shape = MatmulShape::new(16, 1152).unwrap();
    let error = repack_mxfp8_from_bf16(&weights(16, 1152), &shape).unwrap_err();
    assert!(error.contains("kt=1152"), "{error}");
}
