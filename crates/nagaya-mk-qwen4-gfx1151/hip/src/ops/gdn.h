// SPDX-License-Identifier: MIT
// Gated DeltaNet (GDN) core for the 30 linear-attention layers of Qwen4-35B-A3B.
//
// Safetensors head order uses repeat_interleave: value head p (0..31) pairs with key/query head
// kh = p / (kGdnVHeads / kGdnKHeads) = p / 2. linear_attn.norm.weight is plain (no +1 shift), and
// the output gate is sigmoid(z) (output_gate_type = "sigmoid").
#pragma once
#include "common.h"
#include "model.h"
#include "small.h"

namespace qwen4 {

static_assert(model::kGdnKDim == 128 && model::kGdnVDim == 128, "gdn.h assumes 128-wide K/V heads");
static_assert(model::kGdnKHeads == 16 && model::kGdnVHeads == 32, "gdn.h assumes 16 K-heads / 32 V-heads");

struct GdnConvArgs {
  const float *x;         // [t, kGdnConvDim]
  const float *state_in;  // [kGdnConv - 1, kGdnConvDim] (ABI part 1: [30, 3, 8192])
  const float *w;         // [kGdnConvDim, kGdnConv]
  float *y;               // [t, kGdnConvDim]
  float *state_out;       // [kGdnConv - 1, kGdnConvDim] (ABI part 1: [30, 3, 8192])
  uint32_t t;
  float *snap_out;        // optional verify rewind snapshots (nullptr on normal passes)
  uint64_t snap_stride;   // float stride between consecutive per-token snapshot slots
};

__device__ inline float gdn_conv_ext(const GdnConvArgs &a, uint32_t c, uint32_t i) {
  constexpr uint32_t kState = model::kGdnConv - 1;  // 3
  return i < kState ? a.state_in[uint64_t(i) * model::kGdnConvDim + c]
                    : a.x[uint64_t(i - kState) * model::kGdnConvDim + c];
}

__device__ inline void gdn_conv_item(const GdnConvArgs &a, uint32_t c) {
  const float4 wv = *reinterpret_cast<const float4 *>(a.w + uint64_t(c) * model::kGdnConv);
  const float wc[4] = {wv.x, wv.y, wv.z, wv.w};
  for (uint32_t t = 0; t < a.t; ++t) {
    float acc = 0.f;
#pragma unroll
    for (uint32_t j = 0; j < model::kGdnConv; ++j) acc = fmaf(wc[j], gdn_conv_ext(a, c, t + j), acc);
    a.y[uint64_t(t) * model::kGdnConvDim + c] = siluf_(acc);
    if (a.snap_out != nullptr && t + 1 < a.t) {
      float *sn = a.snap_out + uint64_t(t) * a.snap_stride;
#pragma unroll
      for (uint32_t j = 0; j < model::kGdnConv - 1; ++j)
        sn[uint64_t(j) * model::kGdnConvDim + c] = gdn_conv_ext(a, c, t + 1 + j);
    }
  }
#pragma unroll
  for (uint32_t j = 0; j < model::kGdnConv - 1; ++j)
    a.state_out[uint64_t(j) * model::kGdnConvDim + c] = gdn_conv_ext(a, c, a.t + j);
}

__device__ inline void op_gdn_conv(const GdnConvArgs &a, uint32_t wg, uint32_t nwg) {
  for (uint32_t c = wg * kBlockThreads + thread_id(); c < model::kGdnConvDim; c += nwg * kBlockThreads)
    gdn_conv_item(a, c);
}

struct GdnCoreArgs {
  const float *qkv;       // [t, kGdnConvDim]
  const float *z;         // [t, kGdnValDim]
  const float *a;         // [t, kGdnVHeads]
  const float *b;         // [t, kGdnVHeads]
  const float *ssm_a;     // [kGdnVHeads], already -exp(A_log)
  const float *dt_bias;   // [kGdnVHeads]
  const float *gamma;     // [kGdnVDim] (128), plain (no +1)
  const float *state_in;  // [kGdnVHeads, kGdnKDim, kGdnVDim]
  float *y;               // [t, kGdnValDim]
  float *state_out;       // [kGdnVHeads, kGdnKDim, kGdnVDim]
  uint32_t t;
  float *snap_out;        // optional verify rewind snapshots (nullptr on normal passes)
  uint64_t snap_stride;   // float stride between consecutive per-token snapshot slots
};

__device__ inline float gdn_softplus(float x) { return x > 20.f ? x : log1pf(expf(x)); }

constexpr uint32_t kGdnQuad = 4;
constexpr uint32_t kGdnKPerLane = model::kGdnKDim / kGdnQuad;  // 32
constexpr uint32_t kGdnColHalf = model::kGdnVDim / 2;          // 64
static_assert(kBlockThreads == kGdnQuad * kGdnColHalf, "gdn core: one head per 256-thread workgroup");
static_assert(kBlockThreads == 2 * model::kGdnKDim, "gdn core: threads 0..127 take q's l2norm, 128..255 k's");

__device__ inline float gdn_quad_sum(float x) {
  x += __shfl_xor(x, 1, kWave);
  x += __shfl_xor(x, 2, kWave);
  return x;
}

__device__ inline void gdn_core_item(const GdnCoreArgs &a, uint32_t p) {
  static_assert(16 * model::kGdnVDim * sizeof(float) + 2 * model::kGdnKDim * sizeof(float) <= kLdsArenaBytes,
                "gdn state staging (8 KiB) + qkL (1 KiB) fit the 9216-byte LDS arena");
  float *stage = reinterpret_cast<float *>(lds_arena());
  float *qkL = stage + 16 * model::kGdnVDim;  // [2][128]
  __shared__ float red_qk[kBlockThreads / kWave];
  __shared__ float red_o[kBlockThreads / kWave];

  const uint32_t tid = thread_id(), w = tid / kWave;
  const uint32_t j = tid % kGdnQuad, c = tid / kGdnQuad;
  const uint32_t half = tid / model::kGdnKDim, comp = tid % model::kGdnKDim;
  const uint32_t col = c + (j & 1) * kGdnColHalf;
  // Safetensors repeat_interleave head order: value head p pairs with key/query head p / 2.
  const uint32_t kh = p / (model::kGdnVHeads / model::kGdnKHeads);
  const uint64_t qkoff = uint64_t(half) * model::kGdnKeyDim + uint64_t(kh) * model::kGdnKDim;
  const uint64_t voff = 2 * uint64_t(model::kGdnKeyDim) + uint64_t(p) * model::kGdnVDim;
  const uint64_t zoff = uint64_t(p) * model::kGdnVDim;
  const float g_scale = a.ssm_a[p];
  const float dtb = a.dt_bias[p];
  const float gamma_col = a.gamma[col];
  const float kQScale = rsqrtf(float(model::kGdnKDim));
  const float *st_in = a.state_in + uint64_t(p) * model::kGdnKDim * model::kGdnVDim;

  // Coalesced float4 state load through LDS in 8 chunks of 16 x 128 floats (8 KiB each).
  float s0[kGdnKPerLane], s1[kGdnKPerLane];
#pragma unroll
  for (uint32_t ch = 0; ch < model::kGdnKDim / 16; ++ch) {
    const float4 *src4 = reinterpret_cast<const float4 *>(st_in + uint64_t(ch * 16) * model::kGdnVDim);
    float4 *dst4 = reinterpret_cast<float4 *>(stage);
    dst4[tid] = src4[tid];
    dst4[tid + kBlockThreads] = src4[tid + kBlockThreads];
    lds_sync();
#pragma unroll
    for (uint32_t d = 0; d < 4; ++d) {
      const uint32_t i = 4 * ch + d;
      s0[i] = stage[(kGdnQuad * d + j) * model::kGdnVDim + c];
      s1[i] = stage[(kGdnQuad * d + j) * model::kGdnVDim + c + kGdnColHalf];
    }
    lds_sync();
  }

  for (uint32_t t = 0; t < a.t; ++t) {
    const float *row = a.qkv + uint64_t(t) * model::kGdnConvDim;
    const float x = row[qkoff + comp];
    const float sq = wave_sum(x * x);
    if (tid % kWave == 0) red_qk[w] = sq;
    lds_sync();
    const uint32_t r = half * (model::kGdnKDim / kWave);
    const float ss = ((red_qk[r] + red_qk[r + 1]) + red_qk[r + 2]) + red_qk[r + 3];
    const float xn = x * rsqrtf(ss + 1e-6f);
    qkL[half * model::kGdnKDim + comp] = half ? xn : xn * kQScale;
    lds_sync();

    const float v0 = row[voff + c], v1 = row[voff + c + kGdnColHalf];
    const float beta_t = sigmoidf_(a.b[uint64_t(t) * model::kGdnVHeads + p]);
    const float g_t = g_scale * gdn_softplus(a.a[uint64_t(t) * model::kGdnVHeads + p] + dtb);
    const float decay = expf(g_t);

    float kv0 = 0.f, kv1 = 0.f;
#pragma unroll
    for (uint32_t i = 0; i < kGdnKPerLane; ++i) {
      const float kk = qkL[model::kGdnKDim + kGdnQuad * i + j];
      s0[i] *= decay;
      s1[i] *= decay;
      kv0 = fmaf(s0[i], kk, kv0);
      kv1 = fmaf(s1[i], kk, kv1);
    }
    kv0 = gdn_quad_sum(kv0);
    kv1 = gdn_quad_sum(kv1);
    const float d0 = (v0 - kv0) * beta_t, d1 = (v1 - kv1) * beta_t;
    // Prevent compiler from keeping all 32 k values live across both loops (VGPR budget).
    asm volatile("" ::: "memory");

    float o0 = 0.f, o1 = 0.f;
#pragma unroll
    for (uint32_t i = 0; i < kGdnKPerLane; ++i) {
      const float kk = qkL[model::kGdnKDim + kGdnQuad * i + j], qq = qkL[kGdnQuad * i + j];
      s0[i] = fmaf(kk, d0, s0[i]);
      s1[i] = fmaf(kk, d1, s1[i]);
      o0 = fmaf(s0[i], qq, o0);
      o1 = fmaf(s1[i], qq, o1);
    }
    o0 = gdn_quad_sum(o0);
    o1 = gdn_quad_sum(o1);

    const float osq = wave_sum(j == 0 ? o0 * o0 + o1 * o1 : 0.f);
    if (tid % kWave == 0) red_o[w] = osq;
    lds_sync();
    float tot = 0.f;
#pragma unroll
    for (uint32_t i = 0; i < kBlockThreads / kWave; ++i) tot += red_o[i];
    if (j < 2) {
      const float o = j ? o1 : o0;
      const float rms = o * rsqrtf(tot / float(model::kGdnVDim) + model::kRmsEps);
      const float z_t = a.z[uint64_t(t) * model::kGdnValDim + zoff + col];
      a.y[uint64_t(t) * model::kGdnValDim + zoff + col] = rms * gamma_col * sigmoidf_(z_t);
    }
    if (a.snap_out != nullptr && t + 1 < a.t) {
      float *sn_out = a.snap_out + uint64_t(t) * a.snap_stride + uint64_t(p) * model::kGdnKDim * model::kGdnVDim;
      for (uint32_t ch = 0; ch < model::kGdnKDim / 16; ++ch) {
        lds_sync();
#pragma unroll
        for (uint32_t d = 0; d < 4; ++d) {
          const uint32_t i = 4 * ch + d;
          stage[(kGdnQuad * d + j) * model::kGdnVDim + c] = s0[i];
          stage[(kGdnQuad * d + j) * model::kGdnVDim + c + kGdnColHalf] = s1[i];
        }
        lds_sync();
        float4 *dst4 = reinterpret_cast<float4 *>(sn_out + uint64_t(ch * 16) * model::kGdnVDim);
        const float4 *src4 = reinterpret_cast<const float4 *>(stage);
        dst4[tid] = src4[tid];
        dst4[tid + kBlockThreads] = src4[tid + kBlockThreads];
      }
      lds_sync();
    }
  }

  // Coalesced float4 state store through LDS in 8 chunks of 16 x 128 floats.
  float *st_out = a.state_out + uint64_t(p) * model::kGdnKDim * model::kGdnVDim;
#pragma unroll
  for (uint32_t ch = 0; ch < model::kGdnKDim / 16; ++ch) {
    lds_sync();
#pragma unroll
    for (uint32_t d = 0; d < 4; ++d) {
      const uint32_t i = 4 * ch + d;
      stage[(kGdnQuad * d + j) * model::kGdnVDim + c] = s0[i];
      stage[(kGdnQuad * d + j) * model::kGdnVDim + c + kGdnColHalf] = s1[i];
    }
    lds_sync();
    float4 *dst4 = reinterpret_cast<float4 *>(st_out + uint64_t(ch * 16) * model::kGdnVDim);
    const float4 *src4 = reinterpret_cast<const float4 *>(stage);
    dst4[tid] = src4[tid];
    dst4[tid + kBlockThreads] = src4[tid + kBlockThreads];
  }
}

__device__ inline void op_gdn_core(const GdnCoreArgs &a, uint32_t wg, uint32_t nwg) {
  for (uint32_t p = wg; p < model::kGdnVHeads; p += nwg) gdn_core_item(a, p);
}

}  // namespace qwen4
