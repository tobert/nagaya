//! GPU check that the `INT8_G128` matmul of the 8-bit `lm_head` gives the bits of its host model
//! (`host::int8_g128_dot`) for every output, for token counts 1 to 9 (every item shape) and two grid sizes.
//! Equal bits for every `t` also prove that the logits of a token do not depend on the batch it is in.
//!
//! Needs a free `gfx1151` GPU (`nagaya.service` stopped). No checkpoint. Run with `--test-threads=1`.

#![cfg(feature = "hip")]

use nagaya_mk_qwen4_gfx1151::host::int8_g128_dot;

const K: usize = 2048;

fn xorshift(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    x.wrapping_mul(0x2545_f491_4f6c_dd1d)
}

#[test]
fn int8_head_matmul_matches_host_model_bits_for_every_token_count() {
    let n = 16 * 90; // 90 row groups of 16: more items than one workgroup takes in one round at grid 7.
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    // Every byte value, -128 included (the format never forms it, the kernel still converts it exactly).
    let codes: Vec<u8> = (0..n * K).map(|_| xorshift(&mut state) as u8).collect();
    // f16 scales: normal values from 2^-14 to 2^1, plus a few subnormal ones.
    let scales: Vec<u16> = (0..n * 16)
        .map(|i| {
            let r = xorshift(&mut state);
            if i % 97 == 0 {
                (r % 0x3FF + 1) as u16
            } else {
                (((r >> 10) % 16 + 1) as u16 * 0x400) | (r & 0x3FF) as u16
            }
        })
        .collect();
    // Activations of mixed sign and magnitude, like a normalized hidden state with some large entries.
    let t_max = 9;
    let x: Vec<f32> = (0..t_max * K)
        .map(|_| {
            let r = xorshift(&mut state);
            let u = ((r >> 11) as f64 / (1u64 << 53) as f64) as f32 * 2.0 - 1.0;
            u * 2.0f32.powi((r % 9) as i32 - 4)
        })
        .collect();
    let want: Vec<Vec<f32>> = (0..t_max)
        .map(|t| {
            (0..n)
                .map(|r| {
                    int8_g128_dot(
                        &codes[r * K..(r + 1) * K],
                        &scales[r * 16..(r + 1) * 16],
                        &x[t * K..(t + 1) * K],
                    )
                })
                .collect()
        })
        .collect();

    let mut checked = 0usize;
    for (t, grid) in [
        (1, 80),
        (2, 80),
        (3, 80),
        (4, 80),
        (5, 80),
        (8, 80),
        (9, 80),
        (1, 7),
        (6, 7),
    ] {
        let y = nagaya_mk_qwen4_gfx1151::mm_int8_device_check(&codes, &scales, &x[..t * K], grid)
            .expect("run the INT8_G128 check kernel");
        assert_eq!(y.len(), t * n);
        let mut wrong = Vec::new();
        for tok in 0..t {
            for r in 0..n {
                let (got, w) = (y[tok * n + r], want[tok][r]);
                if got.to_bits() != w.to_bits() {
                    wrong.push(format!("t={t} tok={tok} row={r}: device {got:e} host {w:e}"));
                }
                checked += 1;
            }
        }
        assert!(
            wrong.is_empty(),
            "t={t} grid={grid}: {} outputs differ from host::int8_g128_dot, first: {}",
            wrong.len(),
            wrong[..wrong.len().min(8)].join("; ")
        );
    }
    eprintln!("int8 head check: {checked} outputs bit-equal to host::int8_g128_dot");
}
