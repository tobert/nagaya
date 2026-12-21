// SPDX-License-Identifier: MIT
// Matrix multiplication for Qwen4-35B-A3B-FP8: y[t, n] = sum_k W[n, k] * x[t, k].
//
// Weight types:
//   - F32:          [N, K] f32, row_bytes = 4 * K
//   - BF16:         [N, K] bf16, row_bytes = 2 * K (all dense projections)
//   - FP8_BLOCK128: [N, K] f8_e4m3fn + scales [N/128, K/128] f32, row_bytes = K (all routed MoE experts)
//   - INT8_G128:    [N, 2048] int8 + scales [N, 16] f16, row_bytes = 2048 (8-bit lm_head; op_mm only, see below)
//
// Two paths with fixed, grid-independent reduction orders:
//   - op_mm (exact f32): 8 rows x 8 tokens per item, 32-value K units in lane order then wave_sum.
//   - op_mm_wmma (fast):
//       BF16:         64 rows x 64 tokens (4x2 waves), v_wmma_f32_16x16x16_bf16_w32, activations RNE to bf16.
//       FP8_BLOCK128: 128 rows x 16 tokens (8x1 waves), exact E4M3FN -> f16 conversion, v_wmma_f32_16x16x16_f16_w32,
//                     1 scale_inv fmaf per 128-K block, activations RNE to f16 (traps beyond +/-65504 or NaN).
// Both decode (nt <= 16) and prefill (nt > 16) execute the exact same WMMA sequence in K order, so output bits
// are invariant to batch size and segment splitting.
#pragma once
#include "common.h"
#include "small.h"

namespace qwen4 {

namespace wtype {
constexpr uint32_t F32 = 0;
constexpr uint32_t BF16 = 1;
constexpr uint32_t FP8_BLOCK128 = 2;
constexpr uint32_t BF16_TILED = 3;
constexpr uint32_t FP8_TILED = 4;
constexpr uint32_t INT8_G128 = 5;
// Tag of the f16 scale tensor of an INT8_G128 matrix; never a matmul weight type.
constexpr uint32_t F16 = 6;
}  // namespace wtype

typedef _Float16 v16h __attribute__((ext_vector_type(16)));
typedef short v16s __attribute__((ext_vector_type(16)));
typedef float v8f __attribute__((ext_vector_type(8)));

// Exact bit-level conversion of IEEE/OCP E4M3FN byte to IEEE binary16 bit pattern (branchless).
// Every finite E4M3FN value (including subnormals 1..7 * 2^-9 and -0.0) is exact in f16; 0x7f/0xff -> qNaN.
__device__ __attribute__((always_inline)) inline uint16_t fp8_e4m3_to_f16_bits(uint8_t b) {
  const uint32_t s = uint32_t(b & 0x80u) << 8;
  const uint32_t em = uint32_t(b & 0x7fu);
  // Subnormal high bytes for em = 0..7: 0x00, 0x18, 0x1c, 0x1e, 0x20, 0x21, 0x22, 0x23 (low byte is always 0x00).
  const uint32_t sub = __builtin_amdgcn_perm(0x23222120u, 0x1e1c1800u, em) << 8;
  const uint32_t norm = (em + 64u) << 7;
  uint32_t mag = em >= 8u ? norm : sub;
  mag = em == 0x7fu ? 0x7e00u : mag;
  return uint16_t(s | mag);
}

__device__ __attribute__((always_inline)) inline _Float16 fp8_e4m3_to_f16(uint8_t b) {
  union {
    uint16_t u;
    _Float16 h;
  } v{fp8_e4m3_to_f16_bits(b)};
  return v.h;
}

// Weight-only variant: load-time arena validation (`arena.rs`) rejects all E4M3FN NaN codes (0x7f/0xff).
__device__ __attribute__((always_inline)) inline _Float16 fp8_e4m3_to_f16_weight(uint8_t b) {
  const uint32_t s = uint32_t(b & 0x80u) << 8;
  const uint32_t em = uint32_t(b & 0x7fu);
  const uint32_t sub = __builtin_amdgcn_perm(0x23222120u, 0x1e1c1800u, em) << 8;
  const uint32_t norm = (em + 64u) << 7;
  const uint32_t mag = em >= 8u ? norm : sub;
  union {
    uint16_t u;
    _Float16 h;
  } v{uint16_t(s | mag)};
  return v.h;
}

typedef _Float16 v2h __attribute__((ext_vector_type(2)));
typedef short v2s __attribute__((ext_vector_type(2)));

// Two E4M3FN weight bytes of `w` (picked by the perm selector `sel`) to two packed f16, 4 VALU for 2 values.
// The perm puts each byte in the high byte of its 16-bit half. A 16-bit arithmetic shift right by 1 and a clear of
// bit 14 give sign << 15 | (byte & 0x7f) << 7: the f16 bits of the E4M3 value times 2^-8 (E4M3 exponent bias 7,
// f16 bias 15; an E4M3 subnormal becomes an f16 subnormal). One f16 multiply by 2^8 is exact and gives the value.
// Needs f16 denormals (the gfx1151 default; tests/hip_fp8_expand.rs checks all codes). NaN codes 0x7f/0xff have no
// defined result: the arena rejects them at load.
__device__ __attribute__((always_inline)) inline uint32_t fp8x2_to_f16x2_weight(uint32_t w, uint32_t sel) {
  union {
    uint32_t u;
    v2s s;
    v2h h;
  } v{__builtin_amdgcn_perm(0u, w, sel)};
  v.s = v.s >> 1;
  v.u &= 0xbfffbfffu;
  v.h = v.h * v2h{_Float16(256.f), _Float16(256.f)};
  return v.u;
}

// Four E4M3FN weight bytes (little-endian in `w`) to four f16: `lo` = bytes 0, 1 and `hi` = bytes 2, 3, low half
// first. Bit-identical to fp8_e4m3_to_f16_weight for every non-NaN code (tests/hip_fp8_expand.rs).
__device__ __attribute__((always_inline)) inline void fp8x4_to_f16x4_weight(uint32_t w, uint32_t &lo, uint32_t &hi) {
  lo = fp8x2_to_f16x2_weight(w, 0x010c000cu);
  hi = fp8x2_to_f16x2_weight(w, 0x030c020cu);
}

__device__ __attribute__((always_inline)) inline float fp8_e4m3_to_f32(uint8_t b) {
  return float(fp8_e4m3_to_f16(b));
}

__device__ __attribute__((always_inline)) inline short f32_to_bf16_rne(float f) {
  const uint32_t u = __float_as_uint(f);
  if ((u & 0x7f800000u) == 0x7f800000u) QWEN4_HIP_TRAP(kTrapActRange, kTrapFileMm);
  const uint32_t r = u + 0x7fffu + ((u >> 16) & 1u);
  if ((r & 0x7f800000u) == 0x7f800000u) QWEN4_HIP_TRAP(kTrapActRange, kTrapFileMm);
  return short(uint16_t(r >> 16));
}

struct MmArgs {
  uint32_t type;
  const uint8_t *w;      // [N, K] weight bytes
  const float *scales;   // [N/128, K/128] f32 for FP8_BLOCK128, else null
  uint64_t ldw;          // bytes per row of w
  uint32_t n, k, t;      // rows, reduction length, tokens
  const float *x;        // x row t at x + (x_row ? x_row[t] : t) * ldx
  uint32_t ldx;
  const uint32_t *x_row;
  float *y;              // y row t at y + (y_row ? y_row[t] : t) * ldy, col n
  uint32_t ldy;
  const uint32_t *y_row;
  uint32_t ksplit;       // WMMA path only: K slices (0 or 1 = whole)
  float *part;           // [ksplit][t][n] partials when ksplit > 1
  uint32_t xin;          // kXinPlain, kXinSiluSum, kXinSwigluSum
  uint32_t xks;          // split-K count of producer stage(s) when xin != kXinPlain
  const float *xp, *xp2; // producer partial buffers
  float xscale;          // kXinSiluSum scale
  uint32_t yout;         // kYoutPlain, kYoutHcMix
  const float *mix_xn, *mix_z;
  float *mix_out, *mix_inject;
  uint32_t mix_e;
};

constexpr uint32_t kXinPlain = 0, kXinSiluSum = 1, kXinSwigluSum = 2;
constexpr uint32_t kYoutPlain = 0, kYoutHcMix = 1;

constexpr uint32_t kMmRows = kBlockThreads / kWave;  // 8
constexpr uint32_t kMmToks = 8;

// ---- exact f32 path (op_mm) ----

template <uint32_t T>
struct NarrowLd;

template <>
struct NarrowLd<wtype::F32> {
  static constexpr uint32_t kUnitBytes = 128;
  static __device__ inline void w(const uint8_t *row, uint32_t u, float o[32]) {
    const float4 *p = reinterpret_cast<const float4 *>(row + uint64_t(u) * kUnitBytes);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float4 v = p[i];
      o[4 * i] = v.x, o[4 * i + 1] = v.y, o[4 * i + 2] = v.z, o[4 * i + 3] = v.w;
    }
  }
};

template <>
struct NarrowLd<wtype::BF16> {
  static constexpr uint32_t kUnitBytes = 64;
  static __device__ inline void w(const uint8_t *row, uint32_t u, float o[32]) {
    const uint4 *p = reinterpret_cast<const uint4 *>(row + uint64_t(u) * kUnitBytes);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint4 v = p[i];
      const uint32_t d[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        o[8 * i + 2 * e] = __uint_as_float(d[e] << 16);
        o[8 * i + 2 * e + 1] = __uint_as_float(d[e] & 0xffff0000u);
      }
    }
  }
};

template <uint32_t T, uint32_t NU>
__device__ inline float mm_narrow_sum(const uint8_t *wrow, const float *x, uint32_t units, uint32_t lane) {
  using L = NarrowLd<T>;
  float wv[32], xv[32];
  constexpr uint32_t kTouch = NU > 3 ? NU - 1 : 0;
  float touch[kTouch + 1];
#pragma unroll
  for (uint32_t j = 1; j <= kTouch; ++j) {
    const uint32_t u = min(lane + 32 * j, units - 1);
    touch[j - 1] = *reinterpret_cast<const float *>(wrow + uint64_t(u) * L::kUnitBytes);
  }
  float acc = 0.f;
#pragma unroll
  for (uint32_t j = 0; j < NU; ++j) {
    const uint32_t u = min(lane + 32 * j, units - 1);
    L::w(wrow, u, wv);
    const float4 *xp = reinterpret_cast<const float4 *>(x + uint64_t(u) * 32);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float4 v = xp[i];
      xv[4 * i] = v.x, xv[4 * i + 1] = v.y, xv[4 * i + 2] = v.z, xv[4 * i + 3] = v.w;
    }
    if (lane + 32 * j < units) {
#pragma unroll
      for (int e = 0; e < 32; ++e) acc = fmaf(wv[e], xv[e], acc);
    }
  }
#pragma unroll
  for (uint32_t i = 0; i < kTouch; ++i) asm volatile("" ::"v"(touch[i]));
  return acc;
}

__host__ __device__ constexpr uint32_t mm_rows_for_k(uint32_t k) {
  return k == 256 ? 4 * kMmRows : (k == 512 ? 2 * kMmRows : kMmRows);
}

// Dot 32 BF16 weights (4 uint4 loads) with 32 f32 activations (8 float4 loads) in exact 0..31 order.
__device__ __attribute__((always_inline)) inline float mm_dot_bf16_u32(const uint4 w[4], const float *xp, float acc) {
  const float4 *x4 = reinterpret_cast<const float4 *>(xp);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const uint32_t d[4] = {w[i].x, w[i].y, w[i].z, w[i].w};
    const float4 xa = x4[2 * i], xb = x4[2 * i + 1];
    acc = fmaf(__uint_as_float(d[0] << 16), xa.x, acc);
    acc = fmaf(__uint_as_float(d[0] & 0xffff0000u), xa.y, acc);
    acc = fmaf(__uint_as_float(d[1] << 16), xa.z, acc);
    acc = fmaf(__uint_as_float(d[1] & 0xffff0000u), xa.w, acc);
    acc = fmaf(__uint_as_float(d[2] << 16), xb.x, acc);
    acc = fmaf(__uint_as_float(d[2] & 0xffff0000u), xb.y, acc);
    acc = fmaf(__uint_as_float(d[3] << 16), xb.z, acc);
    acc = fmaf(__uint_as_float(d[3] & 0xffff0000u), xb.w, acc);
  }
  return acc;
}

// Dot 32 FP8 weights (2 uint4 loads) * sc with 32 f32 activations (8 float4 loads) in exact 0..31 order.
__device__ __attribute__((always_inline)) inline float mm_dot_fp8_u32(const uint4 w[2], float sc, const float *xp,
                                                                      float acc) {
  const float4 *x4 = reinterpret_cast<const float4 *>(xp);
  const uint32_t words[8] = {w[0].x, w[0].y, w[0].z, w[0].w, w[1].x, w[1].y, w[1].z, w[1].w};
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const uint32_t wd = words[i];
    const float4 xv = x4[i];
    acc = fmaf(fp8_e4m3_to_f32(uint8_t(wd)) * sc, xv.x, acc);
    acc = fmaf(fp8_e4m3_to_f32(uint8_t(wd >> 8)) * sc, xv.y, acc);
    acc = fmaf(fp8_e4m3_to_f32(uint8_t(wd >> 16)) * sc, xv.z, acc);
    acc = fmaf(fp8_e4m3_to_f32(uint8_t(wd >> 24)) * sc, xv.w, acc);
  }
  return acc;
}

// Hoisted 2-unit (K = 2048) BF16 dot: issues all 8 uint4 weight loads upfront (32 VGPRs) for 2x MLP.
__device__ __attribute__((always_inline)) inline float mm_bf16_k2048_sum(const uint8_t *wrow, const float *x,
                                                                         uint32_t lane) {
  const uint4 *p0 = reinterpret_cast<const uint4 *>(wrow + uint64_t(lane) * 64);
  const uint4 *p1 = reinterpret_cast<const uint4 *>(wrow + uint64_t(lane + kWave) * 64);
  uint4 w0[4], w1[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) w0[i] = p0[i];
#pragma unroll
  for (int i = 0; i < 4; ++i) w1[i] = p1[i];
  float acc = mm_dot_bf16_u32(w0, x + uint64_t(lane) * 32, 0.f);
  return mm_dot_bf16_u32(w1, x + uint64_t(lane + kWave) * 32, acc);
}

// Hoisted 2-unit (K = 2048) FP8_BLOCK128 dot: issues all 4 uint4 weight loads upfront (16 VGPRs).
__device__ __attribute__((always_inline)) inline float mm_fp8_k2048_sum(const uint8_t *wrow, const float *srow,
                                                                        const float *x, uint32_t lane) {
  const uint4 *p0 = reinterpret_cast<const uint4 *>(wrow + uint64_t(lane) * 32);
  const uint4 *p1 = reinterpret_cast<const uint4 *>(wrow + uint64_t(lane + kWave) * 32);
  const uint4 w0[2] = {p0[0], p0[1]};
  const uint4 w1[2] = {p1[0], p1[1]};
  const float sc0 = srow[lane / 4];
  const float sc1 = srow[(lane + kWave) / 4];
  float acc = mm_dot_fp8_u32(w0, sc0, x + uint64_t(lane) * 32, 0.f);
  return mm_dot_fp8_u32(w1, sc1, x + uint64_t(lane + kWave) * 32, acc);
}

template <uint32_t T>
__device__ inline void mm_item(const MmArgs &a, uint32_t item) {
  const uint32_t units = a.k / 32;
  const uint32_t rpw = (units == 8) ? 4u : ((units == 16) ? 2u : 1u);
  const uint32_t item_rows = kMmRows * rpw;
  const uint32_t n_rg = (a.n + item_rows - 1) / item_rows;
  const uint32_t rg = item % n_rg, tt = item / n_rg;
  const uint32_t wave = thread_id() / kWave, lane = thread_id() % kWave;
  const uint32_t sub_lanes = kWave / rpw;
  const uint32_t sub_id = lane / sub_lanes, u_lane = lane % sub_lanes;
  const uint32_t n = rg * item_rows + wave * rpw + sub_id;
  const uint32_t t0 = tt * kMmToks;
  const uint32_t nt = min(kMmToks, a.t - t0);
  if (a.xin != kXinPlain || a.yout != kYoutPlain) QWEN4_HIP_TRAP(kTrapBadArgs, kTrapFileMm);
  if (n >= a.n) return;
  const uint8_t *wrow = a.w + uint64_t(n) * a.ldw;
  const float *xr[kMmToks];
#pragma unroll
  for (uint32_t t = 0; t < kMmToks; ++t) {
    const uint32_t tok = t0 + (t < nt ? t : 0);
    xr[t] = a.x + uint64_t(a.x_row ? a.x_row[tok] : tok) * a.ldx;
  }
  const uint32_t k_blocks = a.k / 128;
  const float *srow = T == wtype::FP8_BLOCK128 ? a.scales + uint64_t(n / 128) * k_blocks : nullptr;
  const bool aligned = ((reinterpret_cast<uintptr_t>(wrow) | reinterpret_cast<uintptr_t>(xr[0])) & 15) == 0 &&
                       (a.ldx & 3) == 0;
  if (nt == 1 && aligned) {
    const float *x = xr[0];
    if (rpw > 1) {
      // K = 256 (units = 8, 4 rows/wave) or K = 512 (units = 16, 2 rows/wave).
      float acc = 0.f;
      if constexpr (T == wtype::BF16) {
        const uint4 *p = reinterpret_cast<const uint4 *>(wrow + uint64_t(u_lane) * 64);
        const uint4 wv[4] = {p[0], p[1], p[2], p[3]};
        acc = mm_dot_bf16_u32(wv, x + uint64_t(u_lane) * 32, 0.f);
      } else if constexpr (T == wtype::FP8_BLOCK128) {
        const uint4 *p = reinterpret_cast<const uint4 *>(wrow + uint64_t(u_lane) * 32);
        const uint4 wv[2] = {p[0], p[1]};
        acc = mm_dot_fp8_u32(wv, srow[u_lane / 4], x + uint64_t(u_lane) * 32, 0.f);
      } else {
        float wv[32];
        NarrowLd<wtype::F32>::w(wrow, u_lane, wv);
        const float4 *xp = reinterpret_cast<const float4 *>(x + uint64_t(u_lane) * 32);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const float4 v = xp[i];
          acc = fmaf(wv[4 * i], v.x, acc);
          acc = fmaf(wv[4 * i + 1], v.y, acc);
          acc = fmaf(wv[4 * i + 2], v.z, acc);
          acc = fmaf(wv[4 * i + 3], v.w, acc);
        }
      }
      // Canonicalize -0.0f to +0.0f matching the idle +0.0f lanes of the full 32-lane wave_sum.
      acc = acc + 0.f;
      if (rpw == 2) acc += __shfl_xor(acc, 8, kWave);
      acc += __shfl_xor(acc, 4, kWave);
      acc += __shfl_xor(acc, 2, kWave);
      acc += __shfl_xor(acc, 1, kWave);
      if (u_lane == 0) a.y[uint64_t(a.y_row ? a.y_row[t0] : t0) * a.ldy + n] = acc;
      return;
    }
    const uint32_t nu = (units + kWave - 1) / kWave;
    if constexpr (T == wtype::BF16) {
      if (units == 64) {  // K = 2048
        const float s = wave_sum(mm_bf16_k2048_sum(wrow, x, lane));
        if (lane == 0) a.y[uint64_t(a.y_row ? a.y_row[t0] : t0) * a.ldy + n] = s;
        return;
      }
      if (nu == 4 || nu == 8) {  // K = 4096 and K = 8192
        const float s = wave_sum(nu == 4 ? mm_narrow_sum<wtype::BF16, 4>(wrow, x, units, lane)
                                         : mm_narrow_sum<wtype::BF16, 8>(wrow, x, units, lane));
        if (lane == 0) a.y[uint64_t(a.y_row ? a.y_row[t0] : t0) * a.ldy + n] = s;
        return;
      }
    } else if constexpr (T == wtype::FP8_BLOCK128) {
      if (units == 64) {  // K = 2048 (op_moe_gu)
        const float s = wave_sum(mm_fp8_k2048_sum(wrow, srow, x, lane));
        if (lane == 0) a.y[uint64_t(a.y_row ? a.y_row[t0] : t0) * a.ldy + n] = s;
        return;
      }
    } else if constexpr (T == wtype::F32) {
      if (nu == 2 || nu == 4 || nu == 8) {
        const float sum = nu == 2 ? mm_narrow_sum<wtype::F32, 2>(wrow, x, units, lane)
                                  : (nu == 4 ? mm_narrow_sum<wtype::F32, 4>(wrow, x, units, lane)
                                             : mm_narrow_sum<wtype::F32, 8>(wrow, x, units, lane));
        const float s = wave_sum(sum);
        if (lane == 0) a.y[uint64_t(a.y_row ? a.y_row[t0] : t0) * a.ldy + n] = s;
        return;
      }
    }
  }

  float acc[kMmToks] = {};
  float w[32];
  const uint32_t u_step = rpw > 1 ? units : kWave;
  for (uint32_t u = u_lane; u < units; u += u_step) {
    if constexpr (T == wtype::F32) {
      if (aligned) {
        NarrowLd<wtype::F32>::w(wrow, u, w);
      } else {
        const float *p = reinterpret_cast<const float *>(wrow + uint64_t(u) * 128);
#pragma unroll
        for (int j = 0; j < 32; ++j) w[j] = p[j];
      }
    } else if constexpr (T == wtype::BF16) {
      if (aligned) {
        NarrowLd<wtype::BF16>::w(wrow, u, w);
      } else {
        const uint16_t *p = reinterpret_cast<const uint16_t *>(wrow + uint64_t(u) * 64);
#pragma unroll
        for (int j = 0; j < 32; ++j) w[j] = __uint_as_float(uint32_t(p[j]) << 16);
      }
    } else if constexpr (T == wtype::FP8_BLOCK128) {
      const float sc = srow[u / 4];
      if (aligned) {
        const uint4 *p = reinterpret_cast<const uint4 *>(wrow + uint64_t(u) * 32);
        const uint4 v0 = p[0], v1 = p[1];
        const uint32_t words[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const uint32_t wd = words[i];
          w[4 * i] = fp8_e4m3_to_f32(uint8_t(wd)) * sc;
          w[4 * i + 1] = fp8_e4m3_to_f32(uint8_t(wd >> 8)) * sc;
          w[4 * i + 2] = fp8_e4m3_to_f32(uint8_t(wd >> 16)) * sc;
          w[4 * i + 3] = fp8_e4m3_to_f32(uint8_t(wd >> 24)) * sc;
        }
      } else {
        const uint8_t *p = wrow + uint64_t(u) * 32;
#pragma unroll
        for (int j = 0; j < 32; ++j) w[j] = fp8_e4m3_to_f32(p[j]) * sc;
      }
    }
#pragma unroll
    for (uint32_t t = 0; t < kMmToks; ++t) {
      if (t < nt) {
        if (aligned) {
          const float4 *xp = reinterpret_cast<const float4 *>(xr[t] + u * 32);
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            const float4 v = xp[i];
            acc[t] = fmaf(w[4 * i], v.x, acc[t]);
            acc[t] = fmaf(w[4 * i + 1], v.y, acc[t]);
            acc[t] = fmaf(w[4 * i + 2], v.z, acc[t]);
            acc[t] = fmaf(w[4 * i + 3], v.w, acc[t]);
          }
        } else {
          const float *xp = xr[t] + u * 32;
#pragma unroll
          for (int j = 0; j < 32; ++j) acc[t] = fmaf(w[j], xp[j], acc[t]);
        }
      }
    }
  }
#pragma unroll
  for (uint32_t t = 0; t < kMmToks; ++t) {
    float s = acc[t];
    if (rpw > 1) {
      s = s + 0.f;
      if (rpw == 2) s += __shfl_xor(s, 8, kWave);
      s += __shfl_xor(s, 4, kWave);
      s += __shfl_xor(s, 2, kWave);
      s += __shfl_xor(s, 1, kWave);
    } else {
      s = wave_sum(s);
    }
    if (t < nt && u_lane == 0) {
      const uint32_t tok = t0 + t;
      a.y[uint64_t(a.y_row ? a.y_row[tok] : tok) * a.ldy + n] = s;
    }
  }
}

__device__ inline uint32_t mm_items(const MmArgs &a) {
  const uint32_t rows = mm_rows_for_k(a.k);
  return ((a.n + rows - 1) / rows) * ((a.t + kMmToks - 1) / kMmToks);
}

template <uint32_t T>
__device__ inline void op_mm_t(const MmArgs &a, uint32_t wg, uint32_t nwg) {
  const uint32_t items = mm_items(a);
  for (uint32_t i = wg; i < items; i += nwg) mm_item<T>(a, i);
}

// Weight loads go through the global address space (global_load, not flat_load): a flat load also counts in lgkmcnt,
// so each LDS wait in the loop would also wait for the weight lookahead. The load uses a plain vector type, because a
// uint4 copy reads through a generic `this` and drops the address space.
typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));
typedef __attribute__((address_space(1))) const u32x4 global_u32x4;

__device__ __attribute__((always_inline)) inline uint4 load_global_u4(const uint8_t *p) {
  const u32x4 v = *(const global_u32x4 *)(p);  // C-style cast: generic to global address space
  return make_uint4(v.x, v.y, v.z, v.w);
}

__device__ __attribute__((always_inline)) inline uint32_t load_global_u32(const void *p) {
  return *(__attribute__((address_space(1))) const uint32_t *)(p);
}

__device__ __attribute__((always_inline)) inline float4 load_global_f4(const float *p) {
  const u32x4 v = *(const global_u32x4 *)(p);
  return make_float4(__uint_as_float(v.x), __uint_as_float(v.y), __uint_as_float(v.z), __uint_as_float(v.w));
}

// ---- INT8_G128 path (op_mm, the 8-bit lm_head) ----
//
// Codes [N, 2048] int8 row-major (ldw = 2048); a.scales points to [N, 16] IEEE binary16 scales, row-major (one per
// row and 128 columns; the pointer type of MmArgs is float, the data is f16). K must be 2048 and N a multiple of
// kI8Rows. An item is kI8Rows rows (kI8RowsPerWave per wave) by up to kI8Toks tokens; the weights of an item are
// read once for all its tokens, and each lane loads its activation units once per token for the rows of its wave.
//
// Arithmetic of one output (row n, token t), fixed for every t and every item shape (host model:
// host::int8_g128_dot):
//   lane l owns 32-column units u = l and u = l + 32 (unit u is in scale group u / 4);
//   p_u = +0; p_u = fma(f32(code[32u + e]), x[32u + e], p_u) for e = 0..31   (int8 -> f32 is exact);
//   acc = +0; acc = fma(p_l, f32(s[l / 4]), acc); acc = fma(p_{l+32}, f32(s[(l + 32) / 4]), acc)   (f16 -> f32 exact);
//   y = wave_sum(acc) (xor butterfly 16, 8, 4, 2, 1), written by lane 0.
constexpr uint32_t kI8K = 2048;
// 2 rows per wave: in a standalone probe (grid 80, k_mega register budget) 1, 2 and 4 rows per wave read 223, 231 and
// 217 GB/s at t = 1 and 210, 227 and 207 GB/s at t = 2 (2026-12-14); prefetching the next item did not help.
constexpr uint32_t kI8RowsPerWave = 2;
constexpr uint32_t kI8Rows = kMmRows * kI8RowsPerWave;  // 16
constexpr uint32_t kI8Toks = 4;

__device__ __attribute__((always_inline)) inline float i8_byte_to_f32(uint32_t w, uint32_t b) {
  return float(int32_t(w << (24 - 8 * b)) >> 24);
}

// One wave: rows n0 .. n0 + R - 1 for tokens t0 .. t0 + nt - 1. The weights of the R rows load once into registers;
// the tokens then run one after the other in a loop that is not unrolled, so only one token's activations are live
// (64 floats per lane). Unrolled over tokens, the compiler hoists every activation load and spills (192 VGPRs and up
// to 240 spills for 4 tokens, 2026-12-14). The int8 to f32 conversion repeats for each token (2 VALU per byte).
template <uint32_t R = kI8RowsPerWave>
__device__ inline void mm_int8_rows(const MmArgs &a, uint32_t n0, uint32_t t0, uint32_t nt, uint32_t lane) {
  // The activation row of the first token before the weights: its x_row load issued after the weight loads made the
  // wave wait for all of them before any activation load (the vmcnt counter is in order). Weights, scales and
  // activations load through the global address space: a flat load also counts in lgkmcnt, so a wait for a scalar
  // argument load would also wait for them.
  const float *x_first = a.x + uint64_t(a.x_row ? a.x_row[t0] : t0) * a.ldx;
  // Then all weight loads of the wave: R rows x 2 units x 32 bytes per lane (16 R VGPRs).
  uint4 w[R][2][2];
  float sc[R][2];
#pragma unroll
  for (uint32_t r = 0; r < R; ++r) {
    const uint8_t *row = a.w + uint64_t(n0 + r) * kI8K;
#pragma unroll
    for (uint32_t j = 0; j < 2; ++j) {
      const uint8_t *p = row + uint64_t(lane + kWave * j) * 32;
      w[r][j][0] = load_global_u4(p);
      w[r][j][1] = load_global_u4(p + 16);
    }
  }
  // Scales: f16 groups lane / 4 and 8 + lane / 4 of each row, read as whole dwords (the 16-bit d16 loads into one
  // register made the compiler wait for each load in turn). Both groups have the same parity, so the same half.
  const uint32_t half = (lane / 4) & 1;
#pragma unroll
  for (uint32_t r = 0; r < R; ++r) {
    const uint32_t *srow = reinterpret_cast<const uint32_t *>(a.scales) + uint64_t(n0 + r) * (kI8K / 256);
    const uint32_t d0 = load_global_u32(srow + lane / 8), d1 = load_global_u32(srow + 4 + lane / 8);
    sc[r][0] = float(__builtin_bit_cast(_Float16, uint16_t(half ? d0 >> 16 : d0)));
    sc[r][1] = float(__builtin_bit_cast(_Float16, uint16_t(half ? d1 >> 16 : d1)));
  }
#pragma unroll 1
  for (uint32_t t = 0; t < nt; ++t) {
    const uint32_t tok = t0 + t;
    const float *x = t == 0 ? x_first : a.x + uint64_t(a.x_row ? a.x_row[tok] : tok) * a.ldx;
    // The 64 activations of the lane first, so their loads are in flight with the weight loads.
    float4 xv[2][8];
#pragma unroll
    for (uint32_t j = 0; j < 2; ++j)
#pragma unroll
      for (uint32_t i = 0; i < 8; ++i) xv[j][i] = load_global_f4(x + uint64_t(lane + kWave * j) * 32 + 4 * i);
    // Empty asm: the weight words count as changed in each token, so the compiler cannot hoist their conversions
    // out of the loop (64 R floats; it spills them otherwise).
#pragma unroll
    for (uint32_t r = 0; r < R; ++r)
#pragma unroll
      for (uint32_t j = 0; j < 2; ++j)
#pragma unroll
        for (uint32_t k = 0; k < 2; ++k)
          asm volatile("" : "+v"(w[r][j][k].x), "+v"(w[r][j][k].y), "+v"(w[r][j][k].z), "+v"(w[r][j][k].w));
    float acc[R];
#pragma unroll
    for (uint32_t r = 0; r < R; ++r) acc[r] = 0.f;
#pragma unroll
    for (uint32_t j = 0; j < 2; ++j) {
      float p[R];
#pragma unroll
      for (uint32_t r = 0; r < R; ++r) p[r] = 0.f;
#pragma unroll
      for (uint32_t i = 0; i < 8; ++i) {
        const float4 v = xv[j][i];
#pragma unroll
        for (uint32_t r = 0; r < R; ++r) {
          const uint4 q = w[r][j][i / 4];
          const uint32_t wd = (i % 4 == 0) ? q.x : (i % 4 == 1) ? q.y : (i % 4 == 2) ? q.z : q.w;
          p[r] = fmaf(i8_byte_to_f32(wd, 0), v.x, p[r]);
          p[r] = fmaf(i8_byte_to_f32(wd, 1), v.y, p[r]);
          p[r] = fmaf(i8_byte_to_f32(wd, 2), v.z, p[r]);
          p[r] = fmaf(i8_byte_to_f32(wd, 3), v.w, p[r]);
        }
      }
#pragma unroll
      for (uint32_t r = 0; r < R; ++r) acc[r] = fmaf(p[r], sc[r][j], acc[r]);
    }
#pragma unroll
    for (uint32_t r = 0; r < R; ++r) {
      const float s = wave_sum(acc[r]);
      if (lane == 0) a.y[uint64_t(a.y_row ? a.y_row[tok] : tok) * a.ldy + n0 + r] = s;
    }
  }
}

__device__ inline uint32_t mm_int8_items(const MmArgs &a) {
  return (a.n / kI8Rows) * ((a.t + kI8Toks - 1) / kI8Toks);
}

__device__ inline void op_mm_int8(const MmArgs &a, uint32_t wg, uint32_t nwg) {
  const bool aligned = ((reinterpret_cast<uintptr_t>(a.w) | reinterpret_cast<uintptr_t>(a.x)) & 15) == 0 &&
                       (reinterpret_cast<uintptr_t>(a.scales) & 3) == 0 && (a.ldx & 3) == 0;
  if (a.k != kI8K || a.ldw != kI8K || a.n % kI8Rows != 0 || a.t == 0 || !aligned || a.xin != kXinPlain ||
      a.yout != kYoutPlain)
    QWEN4_HIP_TRAP(kTrapBadArgs, kTrapFileMm);
  const uint32_t n_rg = a.n / kI8Rows;
  const uint32_t items = mm_int8_items(a);
  const uint32_t wave = thread_id() / kWave, lane = thread_id() % kWave;
  for (uint32_t i = wg; i < items; i += nwg) {
    const uint32_t rg = i % n_rg, t0 = (i / n_rg) * kI8Toks;
    const uint32_t n0 = rg * kI8Rows + wave * kI8RowsPerWave;
    mm_int8_rows(a, n0, t0, min(kI8Toks, a.t - t0), lane);
  }
}

__device__ inline void op_mm(const MmArgs &a, uint32_t wg, uint32_t nwg) {
  switch (a.type) {
    case wtype::F32: op_mm_t<wtype::F32>(a, wg, nwg); break;
    case wtype::BF16: op_mm_t<wtype::BF16>(a, wg, nwg); break;
    case wtype::FP8_BLOCK128: op_mm_t<wtype::FP8_BLOCK128>(a, wg, nwg); break;
    case wtype::INT8_G128: op_mm_int8(a, wg, nwg); break;
    default: QWEN4_HIP_TRAP(kTrapBadOp, kTrapFileMm);
  }
}

// ---- fast WMMA path (op_mm_wmma + op_mm_ksum) ----

template <uint32_t WN, uint32_t TB>
struct MmShape {
  static constexpr uint32_t kWavesN = WN;
  static constexpr uint32_t kWavesM = kBlockThreads / kWave / WN;
  static constexpr uint32_t kRows = 16 * WN;
  static constexpr uint32_t kTokBlocks = TB;
  static constexpr uint32_t kToks = 16 * TB;
  static constexpr uint32_t kWaveBlocks = TB / kWavesM;
  static_assert(kWavesN * kWavesM == kBlockThreads / kWave && TB % kWavesM == 0, "waves tile the item evenly");
};

using MmDense = MmShape<4, 4>;  // 64 rows x 64 tokens (BF16 dense)
using MmMoe = MmShape<8, 1>;    // 128 rows x 16 tokens (FP8 routed experts)
constexpr uint32_t kMmWmmaRows = MmDense::kRows;  // 64
constexpr uint32_t kMmWmmaToks = MmDense::kToks;  // 64
constexpr uint32_t kMmWmmaChunkUnits = 2;         // 64 K values per general BF16 chunk
constexpr uint32_t kMmWmmaRowHalfs = kMmWmmaChunkUnits * 32 + 8;  // 72 shorts/halves (+8 pad)
static_assert(MmDense::kToks * kMmWmmaRowHalfs * 2 <= kLdsArenaBytes, "64x72 bf16 tile fits the LDS arena");

constexpr uint32_t kBf16DecChunkUnits = 4;                        // 128 K values per decode BF16 chunk
constexpr uint32_t kBf16DecRowHalfs = kBf16DecChunkUnits * 32 + 8;
static_assert(16 * kBf16DecRowHalfs * 2 <= kLdsArenaBytes, "16x136 bf16 tile fits the LDS arena");

constexpr uint32_t kFp8ChunkUnits = 4;                            // 128 K values = 1 exact FP8 scale block
constexpr uint32_t kFp8RowHalfs = kFp8ChunkUnits * 32 + 8;
static_assert(MmMoe::kToks * kFp8RowHalfs * 2 <= kLdsArenaBytes, "16x136 f16 tile fits the LDS arena");

constexpr uint32_t kMaxKsplit = 16;

__host__ __device__ constexpr uint32_t mm_wmma_slice_units(uint32_t units, uint32_t ksplit) {
  const uint32_t raw = (units + ksplit - 1) / ksplit;
  return ((raw + kMmWmmaChunkUnits - 1) / kMmWmmaChunkUnits) * kMmWmmaChunkUnits;
}

__host__ __device__ constexpr bool mm_wmma_ksplit_ok(uint32_t k, uint32_t ksplit) {
  return ksplit >= 1 && (k % 64) == 0 && (ksplit - 1) * mm_wmma_slice_units(k / 32, ksplit) < k / 32;
}

__host__ __device__ constexpr uint32_t mm_wmma_ksplit(uint32_t n, uint32_t k) {
  const uint32_t groups = (n + kMmWmmaRows - 1) / kMmWmmaRows, units = k / 32;
  if (groups >= 40 || units < 32) return 1;
  const uint32_t max_part_ks = (16u * 512u) / n;  // PART_FLOATS / (MAX_PASS_TOKENS * n)
  const uint32_t dec_groups = (n + 2 * kMmWmmaRows - 1) / (2 * kMmWmmaRows);
  uint32_t ks = (80 + dec_groups - 1) / dec_groups;
  if (ks > kMaxKsplit) ks = kMaxKsplit;
  if (ks > units / 8) ks = units / 8;
  if (ks > max_part_ks) ks = max_part_ks;
  while (ks > 1 && !mm_wmma_ksplit_ok(k, ks)) --ks;
  return ks;
}

// Batched 4-wide clamped split-K float4 sum (16 VGPRs instead of 64; exact 0..ks-1 order).
__device__ __attribute__((always_inline)) inline float4 sum_partials_f4(const float *base, uint64_t stride,
                                                                        uint64_t off, uint32_t ks) {
  float4 g = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll 1
  for (uint32_t b = 0; b < ks; b += 4) {
    float4 v[4];
#pragma unroll
    for (uint32_t s = 0; s < 4; ++s) {
      v[s] = *reinterpret_cast<const float4 *>(base + uint64_t(min(b + s, ks - 1)) * stride + off);
    }
#pragma unroll
    for (uint32_t s = 0; s < 4; ++s) {
      if (b + s < ks) {
        g.x += v[s].x;
        g.y += v[s].y;
        g.z += v[s].z;
        g.w += v[s].w;
      }
    }
  }
  return g;
}

// Four consecutive activation values for token `tok` at `k0`. Supports fused staging from split-K partials.
__device__ __attribute__((always_inline)) inline float4 mm_wmma_x4(const MmArgs &a, uint32_t tok, uint32_t k0) {
  if (a.xin == kXinPlain) {
    const float *row = a.x + uint64_t(a.x_row ? a.x_row[tok] : tok) * a.ldx;
    return *reinterpret_cast<const float4 *>(row + k0);
  }
  if (a.xks == 0 || a.xks > kMaxKsplit) QWEN4_HIP_TRAP(kTrapBadArgs, kTrapFileMm);
  const uint64_t stride = uint64_t(a.t) * a.k;
  const uint64_t off = uint64_t(tok) * a.k + k0;
  const float4 g = sum_partials_f4(a.xp, stride, off, a.xks);
  if (a.xin == kXinSiluSum) {
    return make_float4(siluf_(g.x * a.xscale), siluf_(g.y * a.xscale), siluf_(g.z * a.xscale),
                       siluf_(g.w * a.xscale));
  }
  if (a.xin == kXinSwigluSum) {
    const float4 u = sum_partials_f4(a.xp2, stride, off, a.xks);
    return make_float4((g.x * sigmoidf_(g.x)) * u.x, (g.y * sigmoidf_(g.y)) * u.y,
                       (g.z * sigmoidf_(g.z)) * u.z, (g.w * sigmoidf_(g.w)) * u.w);
  }
  QWEN4_HIP_TRAP(kTrapBadArgs, kTrapFileMm);
}

// WMMA operand lanes on gfx1151 (measured by a standalone probe, all 16x16x16 bf16/f16 wave32 forms): output lane
// (r, h = lane / 16) element i is D[m = 2i + h][n = r], and each 16-lane half computes its own 8 rows from its own
// lanes only. B column n for half h is read from lane n + 16h, so B must be replicated in both halves.
//
// B operands for 16-row group `g`, K-unit `u` (32 K): lane (r, either half) gets row r, K 0..15 in `b_lo` and
// K 16..31 in `b_hi`. Lanes r and r + 16 load the same 16 B, so each load instruction reads 256 distinct bytes and
// each weight byte is read once per wave; no cross-lane move is needed.
// BF16_TILED tile (g, u) is 1024 B = four 256 B blocks of [16 rows x 16 B]: K 0..7, K 16..23, K 8..15, K 24..31.
// Weight loads use load_global_u4 (defined before the INT8_G128 path).

__device__ __attribute__((always_inline)) inline void mm_wmma_bf16_load_b(const MmArgs &a, uint32_t g, uint32_t u,
                                                                          uint32_t units, uint32_t r, v16s &b_lo,
                                                                          v16s &b_hi) {
  union {
    v16s v;
    uint4 q[2];
  } lo, hi;
  if (a.type == wtype::BF16_TILED) {
    const uint8_t *tile = a.w + (uint64_t(g) * units + u) * 1024 + r * 16;
    lo.q[0] = load_global_u4(tile);
    lo.q[1] = load_global_u4(tile + 512);
    hi.q[0] = load_global_u4(tile + 256);
    hi.q[1] = load_global_u4(tile + 768);
  } else {
    const uint32_t row = g * 16 + r;
    const uint8_t *p = a.w + uint64_t(row < a.n ? row : 0) * a.ldw + uint64_t(u) * 64;
    lo.q[0] = load_global_u4(p);
    lo.q[1] = load_global_u4(p + 16);
    hi.q[0] = load_global_u4(p + 32);
    hi.q[1] = load_global_u4(p + 48);
  }
  b_lo = lo.v;
  b_hi = hi.v;
}

// Lane l gets lane l ^ 16 (the other wave half): one VALU op, bit-equal to __shfl_xor(x, 16, 32) (an LDS
// ds_bpermute_b32) as measured by the standalone probe.
__device__ __attribute__((always_inline)) inline uint32_t permlane_xor16(uint32_t x) {
  return __builtin_amdgcn_permlanex16(x, x, 0x76543210u, 0xfedcba98u, false, false);
}

// Load 16 FP8 weights (1 x uint4) for 16-row group `g`, K-unit `u`, wave lane `lane`.
// FP8_TILED layout: tile (g, u) is 512 B = [32 x uint4] -> 100% coalesced 512 B wave load.
__device__ __attribute__((always_inline)) inline uint4 mm_wmma_fp8_load_unit(const MmArgs &a, uint32_t g, uint32_t u,
                                                                             uint32_t units, uint32_t lane) {
  if (a.type == wtype::FP8_TILED) {
    const uint8_t *tile = a.w + (uint64_t(g) * units + u) * 512;
    return load_global_u4(tile + lane * 16);
  }
  const uint32_t r = lane % 16, h = lane / 16;
  const uint32_t row = g * 16 + r;
  return *reinterpret_cast<const uint4 *>(a.w + uint64_t(row) * a.ldw + uint64_t(u) * 32 + uint64_t(h) * 16);
}

// Row map for hc_up + hc_mix fused epilogue.
template <class Sh>
__device__ __attribute__((always_inline)) inline uint32_t mm_wmma_row(const MmArgs &a, uint32_t rg, uint32_t wn,
                                                                      uint32_t r) {
  return a.yout == kYoutHcMix ? wn * a.mix_e + rg * 16 + r : rg * Sh::kRows + wn * 16 + r;
}

template <class Sh>
__device__ __attribute__((always_inline)) inline void mm_wmma_check_yout(const MmArgs &a, uint32_t ks) {
  if (a.yout == kYoutPlain) return;
  if constexpr (Sh::kWavesN != 4) QWEN4_HIP_TRAP(kTrapBadArgs, kTrapFileMm);
  if (a.yout != kYoutHcMix || ks > 1 || a.y_row || a.mix_e == 0 || a.mix_e % 16 || a.n != 4 * a.mix_e ||
      a.mix_xn == nullptr || a.mix_out == nullptr || (a.mix_z != nullptr) != (a.mix_inject != nullptr))
    QWEN4_HIP_TRAP(kTrapBadArgs, kTrapFileMm);
}

constexpr uint32_t kHcMixSlotFloats = 4 * 16 * 16;
static_assert(2 * kHcMixSlotFloats * 4 <= kLdsArenaBytes, "two hc_mix slots fit the LDS arena");

__device__ __attribute__((always_inline)) inline void mm_hcmix_put(float *slot, const v8f &acc, uint32_t wn,
                                                                   uint32_t h, uint32_t r) {
#pragma unroll
  for (uint32_t i = 0; i < 8; ++i) slot[(wn * 16 + 2 * i + h) * 16 + r] = acc[i];
}

__device__ __attribute__((always_inline)) inline void mm_hcmix_load(const MmArgs &a, uint32_t rg, uint32_t tok,
                                                                    uint32_t r, float xn[4]) {
  const uint64_t base = uint64_t(tok) * 4 * a.mix_e + rg * 16 + r;
#pragma unroll
  for (uint32_t s = 0; s < 4; ++s) xn[s] = a.mix_xn[base + s * a.mix_e];
}

__device__ __attribute__((always_inline)) inline void mm_hcmix_store(const MmArgs &a, const float *slot,
                                                                     const float xn[4], uint32_t rg, uint32_t tok,
                                                                     uint32_t tl, uint32_t r) {
  float up[4];
#pragma unroll
  for (uint32_t s = 0; s < 4; ++s) up[s] = slot[(s * 16 + tl) * 16 + r];
  a.mix_out[uint64_t(tok) * a.mix_e + rg * 16 + r] = hc_mix_elem(up, xn);
  if (a.mix_z != nullptr && rg == 0 && r < 4) a.mix_inject[tok * 4 + r] = hc_inject_elem(a.mix_z[tok * 4 + r]);
}

// Rows per workgroup item for BF16 WMMA: decode (t <= 16) uses all 8 waves (128 rows) whenever aligned and
// 128-row items already fill >= 64 WGs, otherwise 64 rows (4 waves) so 32-item shapes (n=256 ks=16, n=512 ks=8,
// n=4096 ks=1, n=2048 ks=1) spread across all 40 CUs. Exact same per-row K-slice and WMMA order (segments_exact).
__host__ __device__ constexpr uint32_t mm_wmma_rows_for(uint32_t n, uint32_t t, uint32_t yout, uint32_t mix_e,
                                                        uint32_t /*ks*/) {
  if (t <= 16) {
    if (yout == kYoutPlain && n >= 128 && (n % 128) == 0) return 128;
    if (yout == kYoutHcMix && mix_e >= 32 && (mix_e % 32) == 0) return 128;
  }
  return kMmWmmaRows;
}

// Decode-specialized BF16 WMMA for <= 16 tokens: all 8 waves active (128 rows/WG for aligned plain or 2x16 hc_mix
// channels), 4-unit (128 K) activation staging FIRST (zero vmcnt FIFO stall), then 1-unit weight lookahead (16 VGPRs).
// Same K order and exact same WMMA ops as the general BF16 loop -> identical bits.
__device__ __attribute__((always_inline)) inline void mm_wmma_bf16_decode(const MmArgs &a, uint32_t rg, uint32_t t0,
                                                                          uint32_t nt, uint32_t u0, uint32_t u1,
                                                                          uint32_t slice, uint32_t ks, bool wide128) {
  using Sh = MmDense;
  const uint32_t tid = thread_id();
  const uint32_t wave = tid / kWave, lane = tid % kWave;
  const uint32_t wn = wave % Sh::kWavesN, wm = wave / Sh::kWavesN;
  const uint32_t r = lane % 16, h = lane / 16;
  const uint32_t units = a.k / 32;
  const bool active = wide128 || (wm == 0);
  uint32_t g = 0;
  uint32_t my_rg = rg;
  if (a.yout == kYoutHcMix) {
    my_rg = wide128 ? (2 * rg + wm) : rg;
    g = wn * (a.mix_e / 16) + my_rg;
  } else {
    g = wide128 ? (rg * 8 + wave) : (rg * Sh::kWavesN + wn);
  }
  const uint32_t n = g * 16 + r;
  short *xs = reinterpret_cast<short *>(lds_arena());
  v8f acc = {};
  const uint32_t slice_u = u1 - u0;
  const uint32_t chunk_u = nt == 1 ? 128u : (nt == 2 ? 64u : (nt <= 4 ? 32u : (nt <= 8 ? 16u : 8u)));
  const uint32_t stride_k = min(chunk_u, slice_u) * 32u;
#pragma unroll 1
  for (uint32_t cu0 = u0; cu0 < u1; cu0 += chunk_u) {
    const uint32_t cn = min(chunk_u, u1 - cu0);
    const uint32_t cn_q4 = cn * 8;
    lds_sync();
    if (tid < 32) xs[tid] = 0;
#pragma unroll 1
    for (uint32_t t = 0; t < nt; ++t) {
      short *row_dst = xs + 32 + t * stride_k;
#pragma unroll 1
      for (uint32_t q4 = tid; q4 < cn_q4; q4 += kBlockThreads) {
        const float4 v = mm_wmma_x4(a, t0 + t, cu0 * 32 + q4 * 4);
        short *dst = row_dst + q4 * 4;
        dst[0] = f32_to_bf16_rne(v.x);
        dst[1] = f32_to_bf16_rne(v.y);
        dst[2] = f32_to_bf16_rne(v.z);
        dst[3] = f32_to_bf16_rne(v.w);
      }
    }
    lds_sync();
    if (!active) continue;
    const uint32_t a_base = r < nt ? (32u + r * stride_k) : 0u;
    const uint32_t a_step = r < nt ? 32u : 0u;
    v16s b_lo, b_hi;
    mm_wmma_bf16_load_b(a, g, cu0, units, r, b_lo, b_hi);
#pragma unroll 1
    for (uint32_t uu = 0; uu < cn; ++uu) {
      v16s nb_lo = b_lo, nb_hi = b_hi;
      if (uu + 1 < cn) mm_wmma_bf16_load_b(a, g, cu0 + uu + 1, units, r, nb_lo, nb_hi);
      const short *ap = xs + a_base + uu * a_step;
      const v16s a_lo = *reinterpret_cast<const v16s *>(ap);
      const v16s a_hi = *reinterpret_cast<const v16s *>(ap + 16);
      acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
          a_hi, b_hi, __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a_lo, b_lo, acc));
      b_lo = nb_lo;
      b_hi = nb_hi;
      __builtin_amdgcn_sched_barrier(0);
    }
  }
  if (a.yout == kYoutHcMix) {
    float *slots = reinterpret_cast<float *>(lds_arena());
    if (wide128) {
      float *slot = slots + wm * kHcMixSlotFloats;
      const uint32_t g_tid = thread_id() % (kBlockThreads / 2);
      const uint32_t tl = g_tid / 16, tr = g_tid % 16;
      lds_sync();
      mm_hcmix_put(slot, acc, wn, h, r);
      lds_sync();
#pragma unroll
      for (uint32_t p = 0; p < 2; ++p) {
        const uint32_t row_in_tb = tl + 8 * p;
        if (row_in_tb < nt) {
          float xnv[4];
          mm_hcmix_load(a, my_rg, t0 + row_in_tb, tr, xnv);
          mm_hcmix_store(a, slot, xnv, my_rg, t0 + row_in_tb, row_in_tb, tr);
        }
      }
      lds_sync();
      return;
    }
    const uint32_t tl = thread_id() / 16, tr = thread_id() % 16;
    float xnv[4] = {};
    if (tl < nt) mm_hcmix_load(a, rg, t0 + tl, tr, xnv);
    lds_sync();
    if (wm == 0) mm_hcmix_put(slots, acc, wn, h, r);
    lds_sync();
    if (tl < nt) mm_hcmix_store(a, slots, xnv, rg, t0 + tl, tl, tr);
    lds_sync();
    return;
  }
  if (active && n < a.n) {
#pragma unroll
    for (uint32_t i = 0; i < 8; ++i) {
      const uint32_t t = 2 * i + h;
      if (t < nt) {
        const uint32_t tok = t0 + t;
        if (ks > 1) a.part[(uint64_t(slice) * a.t + tok) * a.n + n] = acc[i];
        else a.y[uint64_t(a.y_row ? a.y_row[tok] : tok) * a.ldy + n] = acc[i];
      }
    }
  }
}

// General BF16 WMMA (64 rows x 64 tokens for prefill; 128 rows x 16 tokens for decode).
__device__ __attribute__((always_inline)) inline void mm_wmma_bf16_item(const MmArgs &a, uint32_t item) {
  using Sh = MmDense;
  const uint32_t ks = a.ksplit > 1 ? a.ksplit : 1;
  const uint32_t slice = item % ks;
  item /= ks;
  const uint32_t n_tt = (a.t + Sh::kToks - 1) / Sh::kToks;
  const uint32_t rg = item / n_tt, tt = item % n_tt;
  const uint32_t wave = thread_id() / kWave, lane = thread_id() % kWave;
  const uint32_t wn = wave % Sh::kWavesN, wm = wave / Sh::kWavesN;
  const uint32_t r = lane % 16, h = lane / 16;
  const uint32_t t0 = tt * Sh::kToks;
  const uint32_t nt = min(Sh::kToks, a.t - t0);
  const uint32_t ntb = (nt + 15) / 16;
  const uint32_t units = a.k / 32;
  const uint32_t us = ks > 1 ? mm_wmma_slice_units(units, ks) : units;
  const uint32_t u0 = slice * us, u1 = min(u0 + us, units);
  if (a.k % 64 || (a.xin == kXinPlain && ((reinterpret_cast<uintptr_t>(a.x) & 15) || (a.ldx & 3))) ||
      (reinterpret_cast<uintptr_t>(a.w) & 15) || (a.ldw & 15))
    QWEN4_HIP_TRAP(kTrapBadArgs, kTrapFileMm);
  if (ks > 1 && (u0 >= u1 || a.y_row)) QWEN4_HIP_TRAP(kTrapBadArgs, kTrapFileMm);
  mm_wmma_check_yout<Sh>(a, ks);
  const bool wide128 = mm_wmma_rows_for(a.n, a.t, a.yout, a.mix_e, ks) == 128;
  if (a.t <= 16 || ntb == 1) {
    mm_wmma_bf16_decode(a, rg, t0, nt, u0, u1, slice, ks, wide128);
    return;
  }
  const uint32_t g = a.yout == kYoutHcMix ? (wn * (a.mix_e / 16) + rg) : (rg * Sh::kWavesN + wn);
  const uint32_t n = g * 16 + r;
  short *xs = reinterpret_cast<short *>(lds_arena());
  v8f acc[Sh::kWaveBlocks] = {};
  for (uint32_t cu0 = u0; cu0 < u1; cu0 += kMmWmmaChunkUnits) {
    const uint32_t cn = min(kMmWmmaChunkUnits, u1 - cu0);
    lds_sync();
    for (uint32_t i = thread_id(); i < Sh::kToks * kMmWmmaChunkUnits * 8; i += kBlockThreads) {
      const uint32_t t = i / (kMmWmmaChunkUnits * 8), q4 = i % (kMmWmmaChunkUnits * 8);
      short b0 = 0, b1 = 0, b2 = 0, b3 = 0;
      if (t < nt && q4 / 8 < cn) {
        const float4 v = mm_wmma_x4(a, t0 + t, cu0 * 32 + q4 * 4);
        b0 = f32_to_bf16_rne(v.x);
        b1 = f32_to_bf16_rne(v.y);
        b2 = f32_to_bf16_rne(v.z);
        b3 = f32_to_bf16_rne(v.w);
      }
      short *dst = xs + t * kMmWmmaRowHalfs + q4 * 4;
      dst[0] = b0;
      dst[1] = b1;
      dst[2] = b2;
      dst[3] = b3;
    }
    lds_sync();
    for (uint32_t uu = 0; uu < cn; ++uu) {
      const uint32_t u = cu0 + uu;
      v16s b_lo, b_hi;
      mm_wmma_bf16_load_b(a, g, u, units, r, b_lo, b_hi);
#pragma unroll
      for (uint32_t tb = 0; tb < Sh::kWaveBlocks; ++tb) {
        const uint32_t gtb = wm * Sh::kWaveBlocks + tb;
        if (gtb >= ntb) continue;
        const short *ap = xs + (gtb * 16 + r) * kMmWmmaRowHalfs + uu * 32;
        const v16s a_lo = *reinterpret_cast<const v16s *>(ap);
        const v16s a_hi = *reinterpret_cast<const v16s *>(ap + 16);
        acc[tb] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
            a_hi, b_hi, __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a_lo, b_lo, acc[tb]));
      }
    }
  }
  if (a.yout == kYoutHcMix) {
    float *slots = reinterpret_cast<float *>(lds_arena());
    const uint32_t g_tid = thread_id() % (kBlockThreads / Sh::kWavesM);
    const uint32_t tl = g_tid / 16, tr = g_tid % 16;  // 0..7, 0..15 (2 passes for 16 rows)
#pragma unroll
    for (uint32_t tb = 0; tb < Sh::kWaveBlocks; ++tb) {
      const uint32_t gtb = wm * Sh::kWaveBlocks + tb;
      float *slot = slots + wm * kHcMixSlotFloats;
      lds_sync();
      if (gtb < ntb) mm_hcmix_put(slot, acc[tb], wn, h, r);
      lds_sync();
      if (gtb < ntb) {
#pragma unroll
        for (uint32_t p = 0; p < 2; ++p) {
          const uint32_t row_in_tb = tl + 8 * p;
          const uint32_t t = gtb * 16 + row_in_tb;
          if (t < nt) {
            float xnv[4];
            mm_hcmix_load(a, rg, t0 + t, tr, xnv);
            mm_hcmix_store(a, slot, xnv, rg, t0 + t, row_in_tb, tr);
          }
        }
      }
    }
    lds_sync();
    return;
  }
  if (n < a.n) {
#pragma unroll
    for (uint32_t tb = 0; tb < Sh::kWaveBlocks; ++tb) {
      const uint32_t gtb = wm * Sh::kWaveBlocks + tb;
      if (gtb >= ntb) continue;
#pragma unroll
      for (uint32_t i = 0; i < 8; ++i) {
        const uint32_t t = gtb * 16 + 2 * i + h;
        if (t < nt) {
          const uint32_t tok = t0 + t;
          if (ks > 1) a.part[(uint64_t(slice) * a.t + tok) * a.n + n] = acc[tb][i];
          else a.y[uint64_t(a.y_row ? a.y_row[tok] : tok) * a.ldy + n] = acc[tb][i];
        }
      }
    }
  }
}

// FP8_TILED unit load as a global (address space 1) load: unlike a flat load it does not count in lgkmcnt, so the
// LDS waits of the WMMA loop do not also wait for it.
__device__ __attribute__((always_inline)) inline uint4 mm_wmma_fp8_load_unit_global(const MmArgs &a, uint32_t g,
                                                                                    uint32_t u, uint32_t units,
                                                                                    uint32_t lane) {
  typedef uint32_t v4u __attribute__((ext_vector_type(4)));
  const v4u v = *(__attribute__((address_space(1))) const v4u *)(a.w + (uint64_t(g) * units + u) * 512 + lane * 16);
  return make_uint4(v.x, v.y, v.z, v.w);
}

// FP8_BLOCK128 / FP8_TILED WMMA for MoE experts (128 rows x 16 tokens, 8 waves along N, 128 K values per chunk).
// Stages activations first (zero vmcnt FIFO stall), optionally fusing SwiGLU from `gu` (`a.xin == 3`), then streams
// 16-row tiled weights with 1-unit lookahead (8 VGPRs).
// kBlockAhead (FP8_TILED only): global loads, and the 4 units of the next 128-K block load while the current block
// computes (32 VGPRs); the first block loads before activation staging. Same arithmetic, same bits. It pays for the
// short items of moe_down (K = 512) and costs moe_gu (K = 2048) time, by measurement (2026-12-13).
template <bool kBlockAhead = false>
__device__ __attribute__((always_inline)) inline void mm_wmma_fp8_moe_item(const MmArgs &a, uint32_t item) {
  using Sh = MmMoe;
  const uint32_t n_tt = (a.t + Sh::kToks - 1) / Sh::kToks;
  const uint32_t rg = item / n_tt, tt = item % n_tt;
  const uint32_t tid = thread_id();
  const uint32_t wave = tid / kWave, lane = tid % kWave;
  const uint32_t wn = wave, r = lane % 16, h = lane / 16;
  const uint32_t g = rg * Sh::kWavesN + wn;
  const uint32_t n = g * 16 + r;
  const uint32_t t0 = tt * Sh::kToks;
  const uint32_t nt = min(Sh::kToks, a.t - t0);
  if (a.n % 128 || a.k % 128 || a.ksplit > 1 || (a.xin != kXinPlain && a.xin != 3u) || a.yout != kYoutPlain ||
      a.scales == nullptr || (reinterpret_cast<uintptr_t>(a.x) & 15) || (a.ldx & 3) ||
      (reinterpret_cast<uintptr_t>(a.w) & 15) || (a.ldw & 15))
    QWEN4_HIP_TRAP(kTrapBadArgs, kTrapFileMm);
  if (kBlockAhead && a.type != wtype::FP8_TILED) QWEN4_HIP_TRAP(kTrapBadArgs, kTrapFileMm);
  _Float16 *xs = reinterpret_cast<_Float16 *>(lds_arena());
  const uint32_t units = a.k / 32;
  const uint32_t k_blocks = a.k / 128;
  // The lookahead copies `nblk` after each block; with one block nothing loads it.
  if (kBlockAhead && k_blocks < 2) QWEN4_HIP_TRAP(kTrapBadArgs, kTrapFileMm);
  uint4 blk[kFp8ChunkUnits], nblk[kFp8ChunkUnits];
  if constexpr (kBlockAhead) {
#pragma unroll
    for (uint32_t uu = 0; uu < kFp8ChunkUnits; ++uu) blk[uu] = mm_wmma_fp8_load_unit_global(a, g, uu, units, lane);
  }
  const float *srow = a.scales + uint64_t(rg) * k_blocks;  // all 128 rows of item share row block rg
  const bool stage_all = nt * a.k <= 4096u;
  const uint32_t row_stride = stage_all ? a.k : 128u;
  if (stage_all) {
    const uint32_t k_q4 = a.k >> 2;
    lds_sync();
    if (tid < 32) xs[tid] = _Float16(0.f);
#pragma unroll 1
    for (uint32_t i = tid; i < nt * k_q4; i += kBlockThreads) {
      const uint32_t t = i / k_q4, q4 = i % k_q4;
      const uint32_t tok = t0 + t;
      const float *row = a.x + uint64_t(a.x_row ? a.x_row[tok] : tok) * a.ldx;
      float4 v = *reinterpret_cast<const float4 *>(row + q4 * 4);
      if (a.xin == 3u) {
        const float4 u = *reinterpret_cast<const float4 *>(row + a.k + q4 * 4);
        v.x = (v.x * sigmoidf_(v.x)) * u.x;
        v.y = (v.y * sigmoidf_(v.y)) * u.y;
        v.z = (v.z * sigmoidf_(v.z)) * u.z;
        v.w = (v.w * sigmoidf_(v.w)) * u.w;
      }
      if (!(fabsf(v.x) <= 65504.f && fabsf(v.y) <= 65504.f && fabsf(v.z) <= 65504.f && fabsf(v.w) <= 65504.f))
        QWEN4_HIP_TRAP(kTrapActRange, kTrapFileMm);
      _Float16 *dst = xs + 32 + t * row_stride + q4 * 4;
      dst[0] = _Float16(v.x);
      dst[1] = _Float16(v.y);
      dst[2] = _Float16(v.z);
      dst[3] = _Float16(v.w);
    }
    lds_sync();
  }
  v8f acc = {};
#pragma unroll 1
  for (uint32_t kb = 0; kb < k_blocks; ++kb) {
    const uint32_t k0 = kb * 128;
    const float scale = srow[kb];
    if (!stage_all) {
      lds_sync();
      if (tid < 32) xs[tid] = _Float16(0.f);
#pragma unroll 1
      for (uint32_t i = tid; i < nt * 32; i += kBlockThreads) {
        const uint32_t t = i >> 5, q4 = i & 31;
        const uint32_t tok = t0 + t;
        const float *row = a.x + uint64_t(a.x_row ? a.x_row[tok] : tok) * a.ldx;
        float4 v = *reinterpret_cast<const float4 *>(row + k0 + q4 * 4);
        if (a.xin == 3u) {
          const float4 u = *reinterpret_cast<const float4 *>(row + a.k + k0 + q4 * 4);
          v.x = (v.x * sigmoidf_(v.x)) * u.x;
          v.y = (v.y * sigmoidf_(v.y)) * u.y;
          v.z = (v.z * sigmoidf_(v.z)) * u.z;
          v.w = (v.w * sigmoidf_(v.w)) * u.w;
        }
        if (!(fabsf(v.x) <= 65504.f && fabsf(v.y) <= 65504.f && fabsf(v.z) <= 65504.f && fabsf(v.w) <= 65504.f))
          QWEN4_HIP_TRAP(kTrapActRange, kTrapFileMm);
        _Float16 *dst = xs + 32 + t * 128 + q4 * 4;
        dst[0] = _Float16(v.x);
        dst[1] = _Float16(v.y);
        dst[2] = _Float16(v.z);
        dst[3] = _Float16(v.w);
      }
      lds_sync();
    }
    const uint32_t a_base = r < nt ? (32u + r * row_stride + (stage_all ? k0 : 0u)) : 0u;
    const uint32_t a_step = r < nt ? 32u : 0u;
    if constexpr (kBlockAhead) {
      if (kb + 1 < k_blocks) {
#pragma unroll
        for (uint32_t uu = 0; uu < kFp8ChunkUnits; ++uu)
          nblk[uu] = mm_wmma_fp8_load_unit_global(a, g, (kb + 1) * kFp8ChunkUnits + uu, units, lane);
      }
    }
    uint4 cur = kBlockAhead ? blk[0] : mm_wmma_fp8_load_unit(a, g, kb * 4, units, lane);
    v8f partial = {};
#pragma unroll
    for (uint32_t uu = 0; uu < kFp8ChunkUnits; ++uu) {
      uint4 nxt = cur;
      if (uu + 1 < kFp8ChunkUnits)
        nxt = kBlockAhead ? blk[uu + 1] : mm_wmma_fp8_load_unit(a, g, kb * 4 + uu + 1, units, lane);
      union {
        v16h v;
        uint32_t w[8];
      } mine, other;
      const uint32_t words[4] = {cur.x, cur.y, cur.z, cur.w};
#pragma unroll
      for (int j = 0; j < 4; ++j) fp8x4_to_f16x4_weight(words[j], mine.w[2 * j], mine.w[2 * j + 1]);
#pragma unroll
      for (int j = 0; j < 8; ++j) other.w[j] = int32_t(permlane_xor16(uint32_t(mine.w[j])));
      const v16h b_lo = h == 0 ? mine.v : other.v;
      const v16h b_hi = h == 0 ? other.v : mine.v;
      const _Float16 *ap = xs + a_base + uu * a_step;
      const v16h a_lo = *reinterpret_cast<const v16h *>(ap);
      const v16h a_hi = *reinterpret_cast<const v16h *>(ap + 16);
      partial = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
          a_hi, b_hi, __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_lo, b_lo, partial));
      cur = nxt;
      __builtin_amdgcn_sched_barrier(0);
    }
    if constexpr (kBlockAhead) {
#pragma unroll
      for (uint32_t uu = 0; uu < kFp8ChunkUnits; ++uu) blk[uu] = nblk[uu];
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] = fmaf(scale, partial[i], acc[i]);
  }
#pragma unroll
  for (uint32_t i = 0; i < 8; ++i) {
    const uint32_t t = 2 * i + h;
    if (t < nt) {
      const uint32_t tok = t0 + t;
      a.y[uint64_t(a.y_row ? a.y_row[tok] : tok) * a.ldy + n] = acc[i];
    }
  }
}

__device__ inline uint32_t mm_wmma_items(const MmArgs &a) {
  const uint32_t ks = a.ksplit > 1 ? a.ksplit : 1;
  const uint32_t rows = mm_wmma_rows_for(a.n, a.t, a.yout, a.mix_e, ks);
  return ((a.n + rows - 1) / rows) * ((a.t + kMmWmmaToks - 1) / kMmWmmaToks) * ks;
}

__device__ __attribute__((always_inline)) inline void op_mm_wmma(const MmArgs &a, uint32_t wg, uint32_t nwg) {
  if (a.type != wtype::BF16 && a.type != wtype::BF16_TILED) QWEN4_HIP_TRAP(kTrapBadOp, kTrapFileMm);
  const uint32_t items = mm_wmma_items(a);
  for (uint32_t i = wg; i < items; i += nwg) mm_wmma_bf16_item(a, i);
}

template <uint32_t MAX_S>
__device__ __attribute__((always_inline)) inline float sum_partials_f1_n(const float *base, uint64_t stride,
                                                                         uint64_t idx, uint32_t ks) {
  float v[MAX_S];
#pragma unroll
  for (uint32_t k = 0; k < MAX_S; ++k) v[k] = base[uint64_t(min(k, ks - 1)) * stride + idx];
  float s = 0.f;
#pragma unroll
  for (uint32_t k = 0; k < MAX_S; ++k) {
    if (k < ks) s += v[k];
  }
  return s;
}

__device__ inline void op_mm_ksum(const MmArgs &a, uint32_t wg, uint32_t nwg) {
  const uint32_t ks = a.ksplit;
  if (ks <= 1 || ks > kMaxKsplit || a.part == nullptr) QWEN4_HIP_TRAP(kTrapBadArgs, kTrapFileMm);
  const uint32_t total = a.t * a.n;
  const uint64_t stride = uint64_t(a.t) * a.n;
  for (uint32_t idx = wg * kBlockThreads + thread_id(); idx < total; idx += nwg * kBlockThreads) {
    const uint32_t tok = idx / a.n, col = idx % a.n;
    const float s = ks <= 4 ? sum_partials_f1_n<4>(a.part, stride, idx, ks)
                            : (ks <= 8 ? sum_partials_f1_n<8>(a.part, stride, idx, ks)
                                       : sum_partials_f1_n<kMaxKsplit>(a.part, stride, idx, ks));
    a.y[uint64_t(tok) * a.ldy + col] = s;
  }
}

}  // namespace qwen4
