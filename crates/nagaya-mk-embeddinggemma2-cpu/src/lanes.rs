//! Vector primitives (`F4` SSE2, `F8` AVX2, `F16` AVX-512F) and fixed 8-lane non-FMA dot products for both `f32`
//! activations and `BF16` (`u16`) weights.
//!
//! Every level performs identical IEEE-754 non-FMA operations in the exact same order so scalar, SSE2, AVX2, and
//! AVX-512 produce bit-identical outputs (spec 3.2c, spec 8.5).

/// A vector of `N` `f32` lanes and a matching lane mask `M`.
pub trait Vf: Copy {
    const N: usize;
    type M: Copy;
    fn zero() -> Self;
    fn splat(v: f32) -> Self;
    fn at(s: &[f32], i: usize) -> Self;
    fn put(self, s: &mut [f32], i: usize);
    fn add(self, o: Self) -> Self;
    fn sub(self, o: Self) -> Self;
    fn mul(self, o: Self) -> Self;
    fn div(self, o: Self) -> Self;
    fn abs_bits_gt(self, c: u32) -> Self::M;
    fn negative(self) -> Self::M;
    fn and(a: Self::M, b: Self::M) -> Self::M;
    fn and_not(a: Self::M, b: Self::M) -> Self::M;
    fn any(m: Self::M) -> bool;
    fn select(m: Self::M, a: Self, b: Self) -> Self;
    fn trunc(self) -> Self;
    fn pow2(self) -> Self;

    #[inline(always)]
    fn map(self, f: impl Fn(f32) -> f32) -> Self {
        let mut a = [0.0f32; 16];
        self.put(&mut a, 0);
        for v in &mut a[..Self::N] {
            *v = f(*v);
        }
        Self::at(&a, 0)
    }
}

/// Vectorized `libm::expf` (FreeBSD `expf` algorithm) giving bit-exact results for every lane.
/// Falls back lane-by-lane to `libm::expf` if any lane is NaN, large positive, or in `(-103.97, -87.34)`.
#[inline(always)]
pub fn exp<V: Vf>(x: V) -> V {
    const LN2_HI: f32 = f32::from_bits(0x3f31_7200);
    const LN2_LO: f32 = f32::from_bits(0x35bf_be8e);
    const INV_LN2: f32 = f32::from_bits(0x3fb8_aa3b);
    const P1: f32 = f32::from_bits(0x3e2a_aa8f);
    const P2: f32 = f32::from_bits(0xbb35_5215);
    let neg = x.negative();
    let big = x.abs_bits_gt(0x42ae_ac4f);
    let zero = V::and_not(x.abs_bits_gt(0x7f80_0000), V::and(neg, x.abs_bits_gt(0x42cf_f1b4)));
    if V::any(V::and_not(zero, big)) {
        return x.map(libm::expf);
    }
    let half = V::select(neg, V::splat(-0.5), V::splat(0.5));
    let k_far = V::splat(INV_LN2).mul(x).add(half).trunc();
    let k_near = V::select(neg, V::splat(-1.0), V::splat(1.0));
    let kf = V::select(
        x.abs_bits_gt(0x3f85_1592),
        k_far,
        V::select(x.abs_bits_gt(0x3eb1_7218), k_near, V::zero()),
    );
    let hi = x.sub(kf.mul(V::splat(LN2_HI)));
    let lo = kf.mul(V::splat(LN2_LO));
    let r = hi.sub(lo);
    let rr = r.mul(r);
    let c = r.sub(rr.mul(V::splat(P1).add(rr.mul(V::splat(P2)))));
    let q = r.mul(c).div(V::splat(2.0).sub(c));
    let y = V::splat(1.0).add(q.sub(lo).add(hi));
    let main = y.mul(kf.pow2());
    let v = V::select(x.abs_bits_gt(0x3900_0000), main, V::splat(1.0).add(x));
    V::select(zero, V::zero(), v)
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::arch::x86_64::*;

    use super::Vf;

    /// 4 `f32` lanes in an SSE2 register.
    #[derive(Clone, Copy)]
    pub struct F4(pub(super) __m128);

    // SAFETY: SSE/SSE2 are baseline on x86_64; slice accesses check length.
    impl Vf for F4 {
        const N: usize = 4;
        type M = __m128;
        #[inline(always)]
        fn zero() -> Self {
            F4(unsafe { _mm_setzero_ps() })
        }
        #[inline(always)]
        fn splat(v: f32) -> Self {
            F4(unsafe { _mm_set1_ps(v) })
        }
        #[inline(always)]
        fn at(s: &[f32], i: usize) -> Self {
            let c = &s[i..i + 4];
            F4(unsafe { _mm_loadu_ps(c.as_ptr()) })
        }
        #[inline(always)]
        fn put(self, s: &mut [f32], i: usize) {
            let c = &mut s[i..i + 4];
            unsafe { _mm_storeu_ps(c.as_mut_ptr(), self.0) }
        }
        #[inline(always)]
        fn add(self, o: Self) -> Self {
            F4(unsafe { _mm_add_ps(self.0, o.0) })
        }
        #[inline(always)]
        fn sub(self, o: Self) -> Self {
            F4(unsafe { _mm_sub_ps(self.0, o.0) })
        }
        #[inline(always)]
        fn mul(self, o: Self) -> Self {
            F4(unsafe { _mm_mul_ps(self.0, o.0) })
        }
        #[inline(always)]
        fn div(self, o: Self) -> Self {
            F4(unsafe { _mm_div_ps(self.0, o.0) })
        }
        #[inline(always)]
        fn abs_bits_gt(self, c: u32) -> __m128 {
            unsafe {
                let hx = _mm_and_si128(_mm_castps_si128(self.0), _mm_set1_epi32(0x7fff_ffff));
                _mm_castsi128_ps(_mm_cmpgt_epi32(hx, _mm_set1_epi32(c as i32)))
            }
        }
        #[inline(always)]
        fn negative(self) -> __m128 {
            unsafe { _mm_castsi128_ps(_mm_srai_epi32::<31>(_mm_castps_si128(self.0))) }
        }
        #[inline(always)]
        fn and(a: __m128, b: __m128) -> __m128 {
            unsafe { _mm_and_ps(a, b) }
        }
        #[inline(always)]
        fn and_not(a: __m128, b: __m128) -> __m128 {
            unsafe { _mm_andnot_ps(a, b) }
        }
        #[inline(always)]
        fn any(m: __m128) -> bool {
            unsafe { _mm_movemask_ps(m) != 0 }
        }
        #[inline(always)]
        fn select(m: __m128, a: Self, b: Self) -> Self {
            F4(unsafe { _mm_or_ps(_mm_and_ps(m, a.0), _mm_andnot_ps(m, b.0)) })
        }
        #[inline(always)]
        fn trunc(self) -> Self {
            F4(unsafe { _mm_cvtepi32_ps(_mm_cvttps_epi32(self.0)) })
        }
        #[inline(always)]
        fn pow2(self) -> Self {
            unsafe {
                let k = _mm_cvtps_epi32(self.0);
                F4(_mm_castsi128_ps(_mm_slli_epi32::<23>(_mm_add_epi32(
                    k,
                    _mm_set1_epi32(127),
                ))))
            }
        }
    }

    /// 8 `f32` lanes in an AVX2 register.
    #[derive(Clone, Copy)]
    pub struct F8(pub(super) __m256);

    // SAFETY: called only inside `#[target_feature(enable = "avx2")]` functions dispatched by `isa`.
    impl Vf for F8 {
        const N: usize = 8;
        type M = __m256;
        #[inline(always)]
        fn zero() -> Self {
            F8(unsafe { _mm256_setzero_ps() })
        }
        #[inline(always)]
        fn splat(v: f32) -> Self {
            F8(unsafe { _mm256_set1_ps(v) })
        }
        #[inline(always)]
        fn at(s: &[f32], i: usize) -> Self {
            let c = &s[i..i + 8];
            F8(unsafe { _mm256_loadu_ps(c.as_ptr()) })
        }
        #[inline(always)]
        fn put(self, s: &mut [f32], i: usize) {
            let c = &mut s[i..i + 8];
            unsafe { _mm256_storeu_ps(c.as_mut_ptr(), self.0) }
        }
        #[inline(always)]
        fn add(self, o: Self) -> Self {
            F8(unsafe { _mm256_add_ps(self.0, o.0) })
        }
        #[inline(always)]
        fn sub(self, o: Self) -> Self {
            F8(unsafe { _mm256_sub_ps(self.0, o.0) })
        }
        #[inline(always)]
        fn mul(self, o: Self) -> Self {
            F8(unsafe { _mm256_mul_ps(self.0, o.0) })
        }
        #[inline(always)]
        fn div(self, o: Self) -> Self {
            F8(unsafe { _mm256_div_ps(self.0, o.0) })
        }
        #[inline(always)]
        fn abs_bits_gt(self, c: u32) -> __m256 {
            unsafe {
                let hx = _mm256_and_si256(_mm256_castps_si256(self.0), _mm256_set1_epi32(0x7fff_ffff));
                _mm256_castsi256_ps(_mm256_cmpgt_epi32(hx, _mm256_set1_epi32(c as i32)))
            }
        }
        #[inline(always)]
        fn negative(self) -> __m256 {
            unsafe { _mm256_castsi256_ps(_mm256_srai_epi32::<31>(_mm256_castps_si256(self.0))) }
        }
        #[inline(always)]
        fn and(a: __m256, b: __m256) -> __m256 {
            unsafe { _mm256_and_ps(a, b) }
        }
        #[inline(always)]
        fn and_not(a: __m256, b: __m256) -> __m256 {
            unsafe { _mm256_andnot_ps(a, b) }
        }
        #[inline(always)]
        fn any(m: __m256) -> bool {
            unsafe { _mm256_movemask_ps(m) != 0 }
        }
        #[inline(always)]
        fn select(m: __m256, a: Self, b: Self) -> Self {
            F8(unsafe { _mm256_blendv_ps(b.0, a.0, m) })
        }
        #[inline(always)]
        fn trunc(self) -> Self {
            F8(unsafe { _mm256_cvtepi32_ps(_mm256_cvttps_epi32(self.0)) })
        }
        #[inline(always)]
        fn pow2(self) -> Self {
            unsafe {
                let k = _mm256_cvtps_epi32(self.0);
                F8(_mm256_castsi256_ps(_mm256_slli_epi32::<23>(_mm256_add_epi32(
                    k,
                    _mm256_set1_epi32(127),
                ))))
            }
        }
    }

    /// 16 `f32` lanes in an AVX-512F register.
    #[derive(Clone, Copy)]
    pub struct F16(pub(super) __m512);

    // SAFETY: called only inside `#[target_feature(enable = "avx512f")]` functions dispatched by `isa`.
    impl Vf for F16 {
        const N: usize = 16;
        type M = __mmask16;
        #[inline(always)]
        fn zero() -> Self {
            F16(unsafe { _mm512_setzero_ps() })
        }
        #[inline(always)]
        fn splat(v: f32) -> Self {
            F16(unsafe { _mm512_set1_ps(v) })
        }
        #[inline(always)]
        fn at(s: &[f32], i: usize) -> Self {
            let c = &s[i..i + 16];
            F16(unsafe { _mm512_loadu_ps(c.as_ptr()) })
        }
        #[inline(always)]
        fn put(self, s: &mut [f32], i: usize) {
            let c = &mut s[i..i + 16];
            unsafe { _mm512_storeu_ps(c.as_mut_ptr(), self.0) }
        }
        #[inline(always)]
        fn add(self, o: Self) -> Self {
            F16(unsafe { _mm512_add_ps(self.0, o.0) })
        }
        #[inline(always)]
        fn sub(self, o: Self) -> Self {
            F16(unsafe { _mm512_sub_ps(self.0, o.0) })
        }
        #[inline(always)]
        fn mul(self, o: Self) -> Self {
            F16(unsafe { _mm512_mul_ps(self.0, o.0) })
        }
        #[inline(always)]
        fn div(self, o: Self) -> Self {
            F16(unsafe { _mm512_div_ps(self.0, o.0) })
        }
        #[inline(always)]
        fn abs_bits_gt(self, c: u32) -> __mmask16 {
            unsafe {
                let hx = _mm512_and_si512(_mm512_castps_si512(self.0), _mm512_set1_epi32(0x7fff_ffff));
                _mm512_cmpgt_epi32_mask(hx, _mm512_set1_epi32(c as i32))
            }
        }
        #[inline(always)]
        fn negative(self) -> __mmask16 {
            unsafe { _mm512_cmplt_epi32_mask(_mm512_castps_si512(self.0), _mm512_setzero_si512()) }
        }
        #[inline(always)]
        fn and(a: __mmask16, b: __mmask16) -> __mmask16 {
            a & b
        }
        #[inline(always)]
        fn and_not(a: __mmask16, b: __mmask16) -> __mmask16 {
            !a & b
        }
        #[inline(always)]
        fn any(m: __mmask16) -> bool {
            m != 0
        }
        #[inline(always)]
        fn select(m: __mmask16, a: Self, b: Self) -> Self {
            F16(unsafe { _mm512_mask_blend_ps(m, b.0, a.0) })
        }
        #[inline(always)]
        fn trunc(self) -> Self {
            F16(unsafe { _mm512_cvtepi32_ps(_mm512_cvttps_epi32(self.0)) })
        }
        #[inline(always)]
        fn pow2(self) -> Self {
            unsafe {
                let k = _mm512_cvtps_epi32(self.0);
                F16(_mm512_castsi512_ps(_mm512_slli_epi32::<23>(_mm512_add_epi32(
                    k,
                    _mm512_set1_epi32(127),
                ))))
            }
        }
    }
}

#[cfg(not(target_arch = "x86_64"))]
mod plain {
    use super::Vf;

    #[derive(Clone, Copy)]
    pub struct F4([f32; 4]);

    impl F4 {
        #[inline(always)]
        fn zip(self, o: Self, f: impl Fn(f32, f32) -> f32) -> Self {
            F4(std::array::from_fn(|k| f(self.0[k], o.0[k])))
        }
    }

    impl Vf for F4 {
        const N: usize = 4;
        type M = [bool; 4];
        fn zero() -> Self {
            F4([0.0; 4])
        }
        fn splat(v: f32) -> Self {
            F4([v; 4])
        }
        fn at(s: &[f32], i: usize) -> Self {
            F4(s[i..i + 4].try_into().unwrap())
        }
        fn put(self, s: &mut [f32], i: usize) {
            s[i..i + 4].copy_from_slice(&self.0);
        }
        fn add(self, o: Self) -> Self {
            self.zip(o, |a, b| a + b)
        }
        fn sub(self, o: Self) -> Self {
            self.zip(o, |a, b| a - b)
        }
        fn mul(self, o: Self) -> Self {
            self.zip(o, |a, b| a * b)
        }
        fn div(self, o: Self) -> Self {
            self.zip(o, |a, b| a / b)
        }
        fn abs_bits_gt(self, c: u32) -> [bool; 4] {
            self.0.map(|v| (v.to_bits() & 0x7fff_ffff) > c)
        }
        fn negative(self) -> [bool; 4] {
            self.0.map(|v| v.to_bits() >> 31 == 1)
        }
        fn and(a: [bool; 4], b: [bool; 4]) -> [bool; 4] {
            std::array::from_fn(|k| a[k] && b[k])
        }
        fn and_not(a: [bool; 4], b: [bool; 4]) -> [bool; 4] {
            std::array::from_fn(|k| !a[k] && b[k])
        }
        fn any(m: [bool; 4]) -> bool {
            m.iter().any(|&b| b)
        }
        fn select(m: [bool; 4], a: Self, b: Self) -> Self {
            F4(std::array::from_fn(|k| if m[k] { a.0[k] } else { b.0[k] }))
        }
        fn trunc(self) -> Self {
            F4(self.0.map(|v| v as i32 as f32))
        }
        fn pow2(self) -> Self {
            F4(self
                .0
                .map(|k| f32::from_bits(((k as i32).wrapping_add(127) as u32) << 23)))
        }
    }
}

#[cfg(target_arch = "x86_64")]
pub use x86::{F4, F8, F16};

#[cfg(not(target_arch = "x86_64"))]
pub use plain::F4;

/// Fixed pairwise reduction of 8 lanes: `((l0 + l1) + (l2 + l3)) + ((l4 + l5) + (l6 + l7))`.
#[inline(always)]
pub fn join(l: [f32; 8]) -> f32 {
    ((l[0] + l[1]) + (l[2] + l[3])) + ((l[4] + l[5]) + (l[6] + l[7]))
}

#[inline(always)]
fn finish_f32(mut lanes: [f32; 8], a: &[f32], b: &[f32]) -> f32 {
    let chunks = a.len() / 8;
    for (k, lane) in lanes.iter_mut().enumerate().take(a.len() % 8) {
        let i = chunks * 8 + k;
        *lane += a[i] * b[i];
    }
    join(lanes)
}

#[inline(always)]
fn finish_bf16(mut lanes: [f32; 8], x: &[f32], w: &[u16]) -> f32 {
    let chunks = x.len() / 8;
    for (k, lane) in lanes.iter_mut().enumerate().take(x.len() % 8) {
        let i = chunks * 8 + k;
        *lane += x[i] * crate::safetensors::bf16_to_f32(w[i]);
    }
    join(lanes)
}

/// Level-parameterized non-FMA fixed-order dot products.
pub trait Isa {
    type V: Vf;

    /// Computes `R x O` dot products of `f32` activation rows against `f32` key rows.
    fn dots_f32<const R: usize, const O: usize>(xs: [&[f32]; R], ks: [&[f32]; O]) -> [[f32; O]; R];

    /// Computes `R x O` dot products of `f32` activation rows against `BF16` (`u16`) weight rows.
    fn dots_bf16<const R: usize, const O: usize>(xs: [&[f32]; R], ws: [&[u16]; O]) -> [[f32; O]; R];
}

/// SSE2 (baseline on x86_64; plain arrays on other architectures).
pub struct Sse;

#[inline(always)]
fn load_bf16_4(w: &[u16], at: usize) -> F4 {
    #[cfg(target_arch = "x86_64")]
    {
        use std::arch::x86_64::*;
        let c = &w[at..at + 4];
        // SAFETY: `c` has 4 `u16` elements (8 bytes); SSE2 is baseline on x86_64.
        unsafe {
            let v = _mm_loadl_epi64(c.as_ptr().cast::<__m128i>());
            F4(_mm_castsi128_ps(_mm_unpacklo_epi16(_mm_setzero_si128(), v)))
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let arr = [
            crate::safetensors::bf16_to_f32(w[at]),
            crate::safetensors::bf16_to_f32(w[at + 1]),
            crate::safetensors::bf16_to_f32(w[at + 2]),
            crate::safetensors::bf16_to_f32(w[at + 3]),
        ];
        F4::at(&arr, 0)
    }
}

impl Isa for Sse {
    type V = F4;

    #[inline(always)]
    #[allow(clippy::needless_range_loop)]
    fn dots_f32<const R: usize, const O: usize>(xs: [&[f32]; R], ks: [&[f32]; O]) -> [[f32; O]; R] {
        let din = xs[0].len();
        let mut l = [[[F4::zero(); 2]; O]; R];
        for c in 0..din / 8 {
            for h in 0..2 {
                let xc: [F4; R] = std::array::from_fn(|r| F4::at(xs[r], c * 8 + 4 * h));
                let kc: [F4; O] = std::array::from_fn(|o| F4::at(ks[o], c * 8 + 4 * h));
                for r in 0..R {
                    for o in 0..O {
                        l[r][o][h] = l[r][o][h].add(xc[r].mul(kc[o]));
                    }
                }
            }
        }
        std::array::from_fn(|r| {
            std::array::from_fn(|o| {
                let mut lanes = [0.0f32; 8];
                l[r][o][0].put(&mut lanes, 0);
                l[r][o][1].put(&mut lanes, 4);
                finish_f32(lanes, xs[r], ks[o])
            })
        })
    }

    #[inline(always)]
    #[allow(clippy::needless_range_loop)]
    fn dots_bf16<const R: usize, const O: usize>(xs: [&[f32]; R], ws: [&[u16]; O]) -> [[f32; O]; R] {
        let din = xs[0].len();
        let mut l = [[[F4::zero(); 2]; O]; R];
        for c in 0..din / 8 {
            for h in 0..2 {
                let xc: [F4; R] = std::array::from_fn(|r| F4::at(xs[r], c * 8 + 4 * h));
                let wc: [F4; O] = std::array::from_fn(|o| load_bf16_4(ws[o], c * 8 + 4 * h));
                for r in 0..R {
                    for o in 0..O {
                        l[r][o][h] = l[r][o][h].add(xc[r].mul(wc[o]));
                    }
                }
            }
        }
        std::array::from_fn(|r| {
            std::array::from_fn(|o| {
                let mut lanes = [0.0f32; 8];
                l[r][o][0].put(&mut lanes, 0);
                l[r][o][1].put(&mut lanes, 4);
                finish_bf16(lanes, xs[r], ws[o])
            })
        })
    }
}

#[cfg(target_arch = "x86_64")]
pub use wide::{Avx2, Avx512};

#[cfg(target_arch = "x86_64")]
mod wide {
    use std::arch::x86_64::*;

    use super::{F8, F16, Isa, finish_bf16, finish_f32};

    pub struct Avx2;
    pub struct Avx512;

    #[inline(always)]
    fn lanes8(v: __m256) -> [f32; 8] {
        let mut a = [0.0f32; 8];
        // SAFETY: `a` holds 8 `f32`; callers run inside AVX/AVX2/AVX-512 functions.
        unsafe { _mm256_storeu_ps(a.as_mut_ptr(), v) };
        a
    }

    #[inline(always)]
    fn load8_f32(s: &[f32], at: usize) -> __m256 {
        let c = &s[at..at + 8];
        // SAFETY: `c` holds 8 `f32`; callers run inside AVX/AVX2/AVX-512 functions.
        unsafe { _mm256_loadu_ps(c.as_ptr()) }
    }

    #[inline(always)]
    fn load8_bf16(w: &[u16], at: usize) -> __m256 {
        let c = &w[at..at + 8];
        // SAFETY: `c` holds 8 `u16` (16 bytes); callers run inside AVX2/AVX-512 functions.
        unsafe {
            let u16x8 = _mm_loadu_si128(c.as_ptr().cast::<__m128i>());
            let i32x8 = _mm256_cvtepu16_epi32(u16x8);
            _mm256_castsi256_ps(_mm256_slli_epi32::<16>(i32x8))
        }
    }

    impl Isa for Avx2 {
        type V = F8;

        #[inline(always)]
        #[allow(clippy::needless_range_loop)]
        fn dots_f32<const R: usize, const O: usize>(xs: [&[f32]; R], ks: [&[f32]; O]) -> [[f32; O]; R] {
            let din = xs[0].len();
            // SAFETY: caller runs with AVX2 enabled.
            unsafe {
                let mut l = [[_mm256_setzero_ps(); O]; R];
                for c in 0..din / 8 {
                    let xc: [__m256; R] = std::array::from_fn(|r| load8_f32(xs[r], c * 8));
                    for o in 0..O {
                        let k = load8_f32(ks[o], c * 8);
                        for r in 0..R {
                            l[r][o] = _mm256_add_ps(l[r][o], _mm256_mul_ps(xc[r], k));
                        }
                    }
                }
                std::array::from_fn(|r| std::array::from_fn(|o| finish_f32(lanes8(l[r][o]), xs[r], ks[o])))
            }
        }

        #[inline(always)]
        #[allow(clippy::needless_range_loop)]
        fn dots_bf16<const R: usize, const O: usize>(xs: [&[f32]; R], ws: [&[u16]; O]) -> [[f32; O]; R] {
            let din = xs[0].len();
            // SAFETY: caller runs with AVX2 enabled.
            unsafe {
                let mut l = [[_mm256_setzero_ps(); O]; R];
                for c in 0..din / 8 {
                    let xc: [__m256; R] = std::array::from_fn(|r| load8_f32(xs[r], c * 8));
                    for o in 0..O {
                        let w = load8_bf16(ws[o], c * 8);
                        for r in 0..R {
                            l[r][o] = _mm256_add_ps(l[r][o], _mm256_mul_ps(xc[r], w));
                        }
                    }
                }
                std::array::from_fn(|r| std::array::from_fn(|o| finish_bf16(lanes8(l[r][o]), xs[r], ws[o])))
            }
        }
    }

    impl Isa for Avx512 {
        type V = F16;

        #[inline(always)]
        #[allow(clippy::needless_range_loop)]
        fn dots_f32<const R: usize, const O: usize>(xs: [&[f32]; R], ks: [&[f32]; O]) -> [[f32; O]; R] {
            let din = xs[0].len();
            let pairs = O / 2;
            let mut out = [[0.0f32; O]; R];
            // SAFETY: caller runs with AVX-512F enabled.
            unsafe {
                let mut l = [[_mm512_setzero_ps(); O]; R];
                let mut odd = [_mm256_setzero_ps(); R];
                for c in 0..din / 8 {
                    let xc: [__m512; R] = std::array::from_fn(|r| {
                        _mm512_castpd_ps(_mm512_broadcast_f64x4(_mm256_castps_pd(load8_f32(xs[r], c * 8))))
                    });
                    for p in 0..pairs {
                        let lo = _mm512_castps256_ps512(load8_f32(ks[2 * p], c * 8));
                        let k = _mm512_castpd_ps(_mm512_insertf64x4::<1>(
                            _mm512_castps_pd(lo),
                            _mm256_castps_pd(load8_f32(ks[2 * p + 1], c * 8)),
                        ));
                        for r in 0..R {
                            l[r][p] = _mm512_add_ps(l[r][p], _mm512_mul_ps(xc[r], k));
                        }
                    }
                    if O % 2 == 1 {
                        let k = load8_f32(ks[O - 1], c * 8);
                        for r in 0..R {
                            odd[r] = _mm256_add_ps(odd[r], _mm256_mul_ps(_mm512_castps512_ps256(xc[r]), k));
                        }
                    }
                }
                for r in 0..R {
                    for p in 0..pairs {
                        let mut a = [0.0f32; 16];
                        _mm512_storeu_ps(a.as_mut_ptr(), l[r][p]);
                        let (lo, hi) = a.split_at(8);
                        out[r][2 * p] = finish_f32(lo.try_into().unwrap(), xs[r], ks[2 * p]);
                        out[r][2 * p + 1] = finish_f32(hi.try_into().unwrap(), xs[r], ks[2 * p + 1]);
                    }
                    if O % 2 == 1 {
                        out[r][O - 1] = finish_f32(lanes8(odd[r]), xs[r], ks[O - 1]);
                    }
                }
            }
            out
        }

        #[inline(always)]
        #[allow(clippy::needless_range_loop)]
        fn dots_bf16<const R: usize, const O: usize>(xs: [&[f32]; R], ws: [&[u16]; O]) -> [[f32; O]; R] {
            let din = xs[0].len();
            let pairs = O / 2;
            let mut out = [[0.0f32; O]; R];
            // SAFETY: caller runs with AVX-512F enabled (which guarantees AVX2 on x86_64).
            unsafe {
                let mut l = [[_mm512_setzero_ps(); O]; R];
                let mut odd = [_mm256_setzero_ps(); R];
                for c in 0..din / 8 {
                    let xc: [__m512; R] = std::array::from_fn(|r| {
                        _mm512_castpd_ps(_mm512_broadcast_f64x4(_mm256_castps_pd(load8_f32(xs[r], c * 8))))
                    });
                    for p in 0..pairs {
                        let lo = _mm512_castps256_ps512(load8_bf16(ws[2 * p], c * 8));
                        let w = _mm512_castpd_ps(_mm512_insertf64x4::<1>(
                            _mm512_castps_pd(lo),
                            _mm256_castps_pd(load8_bf16(ws[2 * p + 1], c * 8)),
                        ));
                        for r in 0..R {
                            l[r][p] = _mm512_add_ps(l[r][p], _mm512_mul_ps(xc[r], w));
                        }
                    }
                    if O % 2 == 1 {
                        let w = load8_bf16(ws[O - 1], c * 8);
                        for r in 0..R {
                            odd[r] = _mm256_add_ps(odd[r], _mm256_mul_ps(_mm512_castps512_ps256(xc[r]), w));
                        }
                    }
                }
                for r in 0..R {
                    for p in 0..pairs {
                        let mut a = [0.0f32; 16];
                        _mm512_storeu_ps(a.as_mut_ptr(), l[r][p]);
                        let (lo, hi) = a.split_at(8);
                        out[r][2 * p] = finish_bf16(lo.try_into().unwrap(), xs[r], ws[2 * p]);
                        out[r][2 * p + 1] = finish_bf16(hi.try_into().unwrap(), xs[r], ws[2 * p + 1]);
                    }
                    if O % 2 == 1 {
                        out[r][O - 1] = finish_bf16(lanes8(odd[r]), xs[r], ws[O - 1]);
                    }
                }
            }
            out
        }
    }
}
