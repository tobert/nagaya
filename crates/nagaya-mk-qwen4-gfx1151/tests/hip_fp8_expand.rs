//! GPU check that the packed FP8 weight expansion of the routed-expert matmul gives the same f16 bits as the
//! per-byte reference conversion, for every E4M3FN code.
//!
//! Needs a free `gfx1151` GPU (`nagaya.service` stopped). No checkpoint. Run with `--test-threads=1`.

#![cfg(feature = "hip")]

use nagaya_mk_qwen4_gfx1151::formats::decode_e4m3;

/// Exact value of IEEE binary16 bits.
fn f16_value(bits: u16) -> f64 {
    let sign = if bits & 0x8000 != 0 { -1.0 } else { 1.0 };
    let exp = i32::from((bits >> 10) & 0x1f);
    let man = f64::from(bits & 0x3ff);
    assert_ne!(exp, 0x1f, "f16 bits {bits:#06x} are not finite");
    if exp == 0 {
        sign * man * 2f64.powi(-24)
    } else {
        sign * (1.0 + man / 1024.0) * 2f64.powi(exp - 15)
    }
}

#[test]
fn packed_fp8_expansion_matches_reference_for_all_codes() {
    let table = nagaya_mk_qwen4_gfx1151::fp8_expand_device_check().expect("run the FP8 expansion check kernel");
    assert_eq!(table.len(), 256);
    let mut checked = 0;
    let mut wrong = Vec::new();
    for (code, &[reference, packed]) in table.iter().enumerate() {
        let code = code as u8;
        if code & 0x7f == 0x7f {
            continue;
        }
        let want = f64::from(decode_e4m3(code).expect("non-NaN code decodes"));
        assert_eq!(f16_value(reference), want, "reference f16 of code {code:#04x}");
        assert_eq!(
            reference & 0x8000,
            u16::from(code & 0x80) << 8,
            "reference sign of code {code:#04x}"
        );
        if packed != reference {
            wrong.push(format!("{code:#04x}: packed {packed:#06x}, reference {reference:#06x}"));
        }
        checked += 1;
    }
    assert_eq!(checked, 254);
    assert!(
        wrong.is_empty(),
        "{} of 254 codes differ: {}",
        wrong.len(),
        wrong.join("; ")
    );
}
