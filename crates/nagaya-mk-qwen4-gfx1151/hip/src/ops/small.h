// SPDX-License-Identifier: MIT
// Row-wise and elementwise ops: grouped RMSNorm, hyper-connection mix/inject/combine, silu_scale.
// Norm gammas are pre-baked with +1 at arena load time, so y = x * rsqrt(mean(x^2) + eps) * gamma.
#pragma once
#include "common.h"

namespace qwen4 {

struct RmsArgs {
  const float *x;
  uint32_t ldx;
  float *y;
  uint32_t ldy;
  const float *gamma;  // [n_groups * D] or [D] when gamma_per_group == 0
  uint32_t t, n_groups, d;
  uint32_t gamma_per_group;
  float eps;
};

constexpr uint32_t kRmsPerThread = 8;  // d <= 2048

__device__ __attribute__((always_inline)) inline void rms_finish(const float (&xv)[kRmsPerThread],
                                                                 const float (&gv)[kRmsPerThread], uint32_t d,
                                                                 float eps, float *yr, uint32_t tid, float *scratch) {
  float s = 0.f;
#pragma unroll
  for (uint32_t j = 0; j < kRmsPerThread; ++j)
    if (tid + j * kBlockThreads < d) s = fmaf(xv[j], xv[j], s);
  s = block_sum(s, scratch);
  const float r = 1.0f / sqrtf(s / float(d) + eps);
#pragma unroll
  for (uint32_t j = 0; j < kRmsPerThread; ++j) {
    const uint32_t i = tid + j * kBlockThreads;
    if (i < d) yr[i] = xv[j] * r * gv[j];
  }
}

__device__ inline void op_rms(const RmsArgs &a, uint32_t wg, uint32_t nwg) {
  __shared__ float scratch[kBlockThreads / kWave];
  if (a.d == 0) QWEN4_HIP_TRAP(kTrapBadArgs, kTrapFileSmall);
  const uint32_t items = a.t * a.n_groups, tid = thread_id();
  if (a.d <= kRmsPerThread * kBlockThreads) {
    for (uint32_t it = wg; it < items; it += nwg) {
      const uint32_t t = it / a.n_groups, g = it % a.n_groups;
      const float *xr = a.x + uint64_t(t) * a.ldx + uint64_t(g) * a.d;
      const float *gm = a.gamma + (a.gamma_per_group ? uint64_t(g) * a.d : 0);
      float xv[kRmsPerThread], gv[kRmsPerThread];
#pragma unroll
      for (uint32_t j = 0; j < kRmsPerThread; ++j) {
        const uint32_t i = min(tid + j * kBlockThreads, a.d - 1);
        xv[j] = xr[i];
        gv[j] = gm[i];
      }
      rms_finish(xv, gv, a.d, a.eps, a.y + uint64_t(t) * a.ldy + uint64_t(g) * a.d, tid, scratch);
    }
    return;
  }
  // Streaming two-pass RMSNorm for wide rows (d > 2048, e.g. MTP 8192-wide pre_fc_norm_hidden) with zero extra VGPRs.
  for (uint32_t it = wg; it < items; it += nwg) {
    const uint32_t t = it / a.n_groups, g = it % a.n_groups;
    const float *xr = a.x + uint64_t(t) * a.ldx + uint64_t(g) * a.d;
    const float *gm = a.gamma + (a.gamma_per_group ? uint64_t(g) * a.d : 0);
    float *yr = a.y + uint64_t(t) * a.ldy + uint64_t(g) * a.d;
    float s = 0.f;
    for (uint32_t i = tid; i < a.d; i += kBlockThreads) {
      const float v = xr[i];
      s = fmaf(v, v, s);
    }
    s = block_sum(s, scratch);
    const float r = 1.0f / sqrtf(s / float(a.d) + a.eps);
    for (uint32_t i = tid; i < a.d; i += kBlockThreads) yr[i] = xr[i] * r * gm[i];
  }
}

__device__ inline float sigmoidf_(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ inline float siluf_(float x) { return x / (1.0f + expf(-x)); }

struct SiluScaleArgs {
  const float *x;
  float *y;
  uint32_t n;
  float scale;
};

__device__ inline void op_silu_scale(const SiluScaleArgs &a, uint32_t wg, uint32_t nwg) {
  for (uint32_t i = wg * kBlockThreads + thread_id(); i < a.n; i += nwg * kBlockThreads)
    a.y[i] = siluf_(a.x[i] * a.scale);
}

struct HcMixArgs {
  const float *xn;  // [T, 4 * E]
  const float *up;  // [T, 4 * E]
  float *mixed;     // [T, E]
  const float *z;   // [T, 4] or null
  float *inject;    // [T, 4]
  uint32_t t, e;
};

__device__ __attribute__((always_inline)) inline float hc_mix_elem(const float up[4], const float xn[4]) {
  float s = 0.f;
#pragma unroll
  for (uint32_t k = 0; k < 4; ++k) s += sigmoidf_(up[k]) * xn[k];
  return s * 0.25f;
}

__device__ __attribute__((always_inline)) inline float hc_inject_elem(float z) { return 2.0f * sigmoidf_(z * 0.25f); }

__device__ inline void op_hc_mix(const HcMixArgs &a, uint32_t wg, uint32_t nwg) {
  const uint32_t n = a.t * a.e;
  for (uint32_t i = wg * kBlockThreads + thread_id(); i < n; i += nwg * kBlockThreads) {
    const uint32_t t = i / a.e, c = i % a.e;
    const uint64_t base = uint64_t(t) * 4 * a.e + c;
    float up[4], xn[4];
#pragma unroll
    for (uint32_t k = 0; k < 4; ++k) up[k] = a.up[base + k * a.e], xn[k] = a.xn[base + k * a.e];
    a.mixed[i] = hc_mix_elem(up, xn);
    if (a.z != nullptr && c < 4) a.inject[t * 4 + c] = hc_inject_elem(a.z[t * 4 + c]);
  }
}

struct HcCombineArgs {
  float *h;            // [T, 4 * E], updated in place
  const float *out;    // [T, E]
  const float *inject; // [T, 4]
  uint32_t t, e;
};

__device__ inline void op_hc_combine(const HcCombineArgs &a, uint32_t wg, uint32_t nwg) {
  const uint32_t n = a.t * 4 * a.e;
  for (uint32_t i = wg * kBlockThreads + thread_id(); i < n; i += nwg * kBlockThreads) {
    const uint32_t t = i / (4 * a.e), r = i % (4 * a.e), s = r / a.e, c = r % a.e;
    a.h[i] = a.h[i] + a.out[uint64_t(t) * a.e + c] * a.inject[t * 4 + s];
  }
}

struct HcCombineRmsArgs {
  HcCombineArgs c;
  RmsArgs r;
};

__device__ inline void op_hc_combine_rms(const HcCombineRmsArgs &a, uint32_t wg, uint32_t nwg) {
  __shared__ float scratch[kBlockThreads / kWave];
  const uint32_t e = a.c.e;
  if (e == 0 || e > kRmsPerThread * kBlockThreads) QWEN4_HIP_TRAP(kTrapBadArgs, kTrapFileSmall);
  const uint32_t items = a.c.t * 4, tid = thread_id();
  for (uint32_t it = wg; it < items; it += nwg) {
    const uint32_t t = it / 4, g = it % 4;
    float *hr = a.c.h + uint64_t(t) * 4 * e + uint64_t(g) * e;
    const float *gm = a.r.gamma + uint64_t(g) * e;
    float xv[kRmsPerThread], gv[kRmsPerThread];
#pragma unroll
    for (uint32_t j = 0; j < kRmsPerThread; ++j) {
      const uint32_t c = min(tid + j * kBlockThreads, e - 1);
      xv[j] = hr[c] + a.c.out[uint64_t(t) * e + c] * a.c.inject[t * 4 + g];
      gv[j] = gm[c];
    }
#pragma unroll
    for (uint32_t j = 0; j < kRmsPerThread; ++j)
      if (tid + j * kBlockThreads < e) hr[tid + j * kBlockThreads] = xv[j];
    rms_finish(xv, gv, e, a.r.eps, a.r.y + uint64_t(t) * a.r.ldy + uint64_t(g) * e, tid, scratch);
  }
}

}  // namespace qwen4
