// SPDX-License-Identifier: MIT
// Sparse MoE block for Qwen4-35B-A3B-FP8: 256 routed experts (top-8), FP8 [128, 128] block weights,
// intermediate size 512, shared expert intermediate size 512.
#pragma once
#include "common.h"
#include "mm.h"
#include "model.h"
#include "small.h"

namespace qwen4 {

using model::kExperts;
using model::kTopK;

struct MoeRouterArgs {
  const float *logits;  // [T, 256]
  int32_t *topk_idx;    // [T, 8]
  float *topk_w;        // [T, 8]
  uint32_t t;
};

__device__ inline void op_moe_router(const MoeRouterArgs &a, uint32_t wg, uint32_t nwg) {
  __shared__ float scratch[kBlockThreads / kWave];
  float *p = reinterpret_cast<float *>(lds_arena());
  static_assert(kExperts * sizeof(float) <= kLdsArenaBytes, "router probabilities fit the LDS arena");
  static_assert(kExperts == kBlockThreads && kExperts % kWave == 0 && kTopK <= kWave, "router layout");
  const uint32_t tid = thread_id();
  for (uint32_t t = wg; t < a.t; t += nwg) {
    const float *x = a.logits + uint64_t(t) * kExperts;
    float m = x[tid];
    {
      const uint32_t w = tid / kWave, l = tid % kWave;
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor(m, off, kWave));
      if (l == 0) scratch[w] = m;
      lds_sync();
      m = scratch[0];
      for (uint32_t i = 1; i < kBlockThreads / kWave; ++i) m = fmaxf(m, scratch[i]);
      lds_sync();
    }
    const float v = expf(x[tid] - m);
    p[tid] = v;
    const float s = block_sum(v, scratch);
    p[tid] = p[tid] / s;
    lds_sync();
    if (tid < kWave) {
      const int32_t l = int32_t(tid);
      uint32_t taken = 0;
      float my_v = 0.f;
      int32_t my_i = -1;
      for (uint32_t k = 0; k < kTopK; ++k) {
        float bv = -1.f;
        int32_t bi = -1;
#pragma unroll 1
        for (uint32_t j = 0; j < kExperts / kWave; ++j) {
          const float pv = p[uint32_t(l) + kWave * j];
          if (!((taken >> j) & 1u) && pv > bv) {
            bv = pv;
            bi = l + int32_t(kWave * j);
          }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
          const float ov = __shfl_xor(bv, off, kWave);
          const int32_t oi = __shfl_xor(bi, off, kWave);
          if (ov > bv || (ov == bv && oi < bi)) {
            bv = ov;
            bi = oi;
          }
        }
        if (bi < 0) QWEN4_HIP_TRAP(kTrapMoeRoute, kTrapFileMoe);
        if (bi % int32_t(kWave) == l) taken |= 1u << (bi / int32_t(kWave));
        if (uint32_t(l) == k) {
          my_v = bv;
          my_i = bi;
        }
      }
      float sum = 0.f;
      for (uint32_t k = 0; k < kTopK; ++k) sum += __shfl(my_v, int(k), kWave);
      if (uint32_t(l) < kTopK) {
        a.topk_idx[t * kTopK + uint32_t(l)] = my_i;
        a.topk_w[t * kTopK + uint32_t(l)] = my_v / sum;
      }
    }
    lds_sync();
  }
}

struct MoeGroupArgs {
  const int32_t *topk_idx;  // [T, 8]
  uint32_t t;
  uint32_t *count;          // [256]
  uint32_t *offset;         // [257]
  uint32_t *assign;         // [T * 8]
  uint32_t *token;          // [T * 8]
  uint32_t *item_gu;        // [257]
  uint32_t *item_dn;        // [257]
  uint32_t fast;
};

constexpr uint32_t kMoeGuRows = model::kFf;    // 512
constexpr uint32_t kMoeDnRows = model::kEmbd;  // 2048
static_assert(kMoeGuRows % kMmRows == 0 && kMoeDnRows % kMmRows == 0, "expert rows fill exact mm items");
static_assert(kMoeGuRows % MmMoe::kRows == 0 && kMoeDnRows % MmMoe::kRows == 0, "expert rows fill wmma items");

struct MoeTile {
  uint32_t rows_gu, rows_dn, toks;
};
__host__ __device__ constexpr MoeTile moe_tile(uint32_t fast) {
  return fast ? MoeTile{MmMoe::kRows, MmMoe::kRows, MmMoe::kToks} : MoeTile{kMmRows, 2 * kMmRows, kMmToks};
}

__device__ inline void op_moe_group(const MoeGroupArgs &a, uint32_t wg, uint32_t nwg) {
  if (wg != 0) return;
  constexpr uint32_t kMaxA = model::kMaxPassTokens * kTopK;  // 2048
  static_assert(kMaxA * 2 + kExperts * 4 + 3 * (kBlockThreads / kWave) * 4 <= kLdsArenaBytes,
                "group staging fits the arena");
  static_assert(kExperts == kBlockThreads, "one expert per thread");
  uint16_t *ids = reinterpret_cast<uint16_t *>(lds_arena());
  uint32_t *per = reinterpret_cast<uint32_t *>(lds_arena() + kMaxA * 2);
  uint32_t *wtot = per + kExperts;
  const uint32_t na = a.t * kTopK, tid = thread_id(), w = tid / kWave, l = tid % kWave;
  if (na > kMaxA) QWEN4_HIP_TRAP(kTrapMoeGroup, kTrapFileMoe);
  for (uint32_t i = tid; i < na; i += kBlockThreads) {
    const int32_t e = a.topk_idx[i];
    if (e < 0 || e >= int32_t(kExperts)) QWEN4_HIP_TRAP(kTrapMoeGroup, kTrapFileMoe);
    ids[i] = uint16_t(e);
  }
  lds_sync();
  uint32_t c0 = 0;
  for (uint32_t i = 0; i < na; ++i) c0 += ids[i] == tid;
  a.count[tid] = c0;
  const MoeTile tile = moe_tile(a.fast);
  const uint32_t t0 = (c0 + tile.toks - 1) / tile.toks;
  const uint32_t gu_per = 2 * (kMoeGuRows / tile.rows_gu), dn_per = kMoeDnRows / tile.rows_dn;
  uint32_t v[3] = {c0, gu_per * t0, dn_per * t0}, inc[3];
#pragma unroll
  for (int q = 0; q < 3; ++q) {
    uint32_t x = v[q];
#pragma unroll
    for (int off = 1; off < int(kWave); off <<= 1) {
      const uint32_t y = __shfl_up(x, off, kWave);
      if (int(l) >= off) x += y;
    }
    inc[q] = x;
    if (l == kWave - 1) wtot[q * (kBlockThreads / kWave) + w] = x;
  }
  lds_sync();
  uint32_t ex[3];
#pragma unroll
  for (int q = 0; q < 3; ++q) {
    uint32_t base = 0;
    for (uint32_t i = 0; i < w; ++i) base += wtot[q * (kBlockThreads / kWave) + i];
    ex[q] = base + inc[q] - v[q];
  }
  a.offset[tid] = ex[0];
  a.item_gu[tid] = ex[1];
  a.item_dn[tid] = ex[2];
  if (tid == kBlockThreads - 1) {
    a.offset[kExperts] = ex[0] + v[0];
    a.item_gu[kExperts] = ex[1] + v[1];
    a.item_dn[kExperts] = ex[2] + v[2];
  }
  per[tid] = ex[0];
  lds_sync();
  uint32_t j0 = per[tid];
  for (uint32_t i = 0; i < na; ++i) {
    if (ids[i] == tid) {
      a.assign[j0] = i;
      a.token[j0++] = i / kTopK;
    }
  }
}

__device__ inline uint32_t moe_expert_of(const uint32_t *prefix, uint32_t i) {
  uint32_t lo = 0, hi = kExperts;
  while (hi - lo > 1) {
    const uint32_t mid = (lo + hi) / 2;
    if (prefix[mid] <= i) lo = mid;
    else hi = mid;
  }
  return lo;
}

struct MoeFfnArgs {
  const uint8_t *gate, *up, *down;              // [256][rows][k] E4M3FN
  const float *gate_s, *up_s, *down_s;          // [256][rows/128][k/128] f32 scale_inv
  const float *x;                               // [T, 2048]
  float *gu;                                    // [T*8, 1024]: gate | up in grouped order
  float *h;                                     // [T*8, 512]: swiglu in grouped order
  float *y;                                     // [T*8, 2048]: down by assignment id
  const uint32_t *count, *offset, *assign, *token, *item_gu, *item_dn;
  uint32_t fast;
};

__device__ inline void moe_check_total(uint32_t total, uint32_t mats_x_rows, uint32_t rows, uint32_t toks) {
  if (total > mats_x_rows / rows * (model::kMaxPassTokens * kTopK / toks + kExperts))
    QWEN4_HIP_TRAP(kTrapMoeTotal, kTrapFileMoe);
}

__device__ __attribute__((always_inline)) inline void op_moe_gu(const MoeFfnArgs &a, uint32_t wg, uint32_t nwg) {
  const MoeTile tile = moe_tile(a.fast);
  const uint32_t total = a.item_gu[kExperts];
  moe_check_total(total, 2 * kMoeGuRows, tile.rows_gu, tile.toks);
  constexpr uint64_t kScaleStride = (kMoeGuRows / 128) * (model::kEmbd / 128);  // 4 * 16 = 64
  for (uint32_t i = wg; i < total; i += nwg) {
    const uint32_t e = moe_expert_of(a.item_gu, i);
    const uint32_t local = i - a.item_gu[e];
    const uint32_t per = (kMoeGuRows / tile.rows_gu) * ((a.count[e] + tile.toks - 1) / tile.toks);
    const bool is_up = local >= per;
    MmArgs q{};
    q.type = a.fast ? wtype::FP8_TILED : wtype::FP8_BLOCK128;
    q.ldw = model::kEmbd;
    q.w = (is_up ? a.up : a.gate) + uint64_t(e) * kMoeGuRows * model::kEmbd;
    q.scales = (is_up ? a.up_s : a.gate_s) + uint64_t(e) * kScaleStride;
    q.n = kMoeGuRows;
    q.k = model::kEmbd;
    q.t = a.count[e];
    q.x = a.x;
    q.ldx = model::kEmbd;
    q.x_row = a.token + a.offset[e];
    q.y = a.gu + uint64_t(a.offset[e]) * 2 * kMoeGuRows + (is_up ? kMoeGuRows : 0);
    q.ldy = 2 * kMoeGuRows;
    const uint32_t item = is_up ? local - per : local;
    if (a.fast) mm_wmma_fp8_moe_item(q, item);
    else mm_item<wtype::FP8_BLOCK128>(q, item);
  }
}

__device__ __attribute__((always_inline)) inline void op_moe_down(const MoeFfnArgs &a, uint32_t wg, uint32_t nwg) {
  const MoeTile tile = moe_tile(a.fast);
  const uint32_t total = a.item_dn[kExperts];
  moe_check_total(total, kMoeDnRows, tile.rows_dn, tile.toks);
  constexpr uint64_t kScaleStride = (kMoeDnRows / 128) * (kMoeGuRows / 128);  // 16 * 4 = 64
  for (uint32_t i = wg; i < total; i += nwg) {
    const uint32_t e = moe_expert_of(a.item_dn, i);
    MmArgs q{};
    q.type = a.fast ? wtype::FP8_TILED : wtype::FP8_BLOCK128;
    q.ldw = kMoeGuRows;
    q.w = a.down + uint64_t(e) * kMoeDnRows * kMoeGuRows;
    q.scales = a.down_s + uint64_t(e) * kScaleStride;
    q.n = kMoeDnRows;
    q.k = kMoeGuRows;
    q.t = a.count[e];
    if (a.h == nullptr) {
      q.x = a.gu + uint64_t(a.offset[e]) * 2 * kMoeGuRows;
      q.ldx = 2 * kMoeGuRows;
      q.xin = 3u;
    } else {
      q.x = a.h + uint64_t(a.offset[e]) * kMoeGuRows;
      q.ldx = kMoeGuRows;
    }
    q.y = a.y;
    q.ldy = kMoeDnRows;
    q.y_row = a.assign + a.offset[e];
    const uint32_t item = i - a.item_dn[e];
    if (a.fast) mm_wmma_fp8_moe_item<true>(q, item);
    else mm_item<wtype::FP8_BLOCK128>(q, item);
  }
}

struct SwigluArgs {
  const float *g, *u;
  uint32_t ldg, ldu;
  float *out;
  uint32_t ldo;
  uint32_t rows, cols;
};

__device__ inline void op_swiglu(const SwigluArgs &a, uint32_t wg, uint32_t nwg) {
  const uint32_t n = a.rows * a.cols;
  for (uint32_t i = wg * kBlockThreads + thread_id(); i < n; i += nwg * kBlockThreads) {
    const uint32_t r = i / a.cols, c = i % a.cols;
    const float g = a.g[uint64_t(r) * a.ldg + c];
    a.out[uint64_t(r) * a.ldo + c] = (g * sigmoidf_(g)) * a.u[uint64_t(r) * a.ldu + c];
  }
}

struct MoeCombineArgs {
  const float *y;           // [T*8, 2048] by assignment id
  const int32_t *topk_idx;  // [T, 8]
  const float *topk_w;      // [T, 8]
  const float *shared;      // [T, 2048]
  const float *shared_gate; // [T]
  float *out;               // [T, 2048]
  uint32_t t;
};

__device__ inline void op_moe_combine(const MoeCombineArgs &a, uint32_t wg, uint32_t nwg) {
  static_assert(model::kEmbd % kBlockThreads == 0, "moe combine assumes one token per workgroup");
  const uint32_t E = model::kEmbd, n = a.t * E;
  const uint32_t tid = thread_id();
  uint32_t *order = reinterpret_cast<uint32_t *>(lds_arena());
  float *weights = reinterpret_cast<float *>(order + kTopK);
  int32_t *idx = reinterpret_cast<int32_t *>(weights + kTopK);
  for (uint32_t base = wg * kBlockThreads; base < n; base += nwg * kBlockThreads) {
    const uint32_t t = base / E, c = base % E + tid;
    if (tid == 0) {
      for (uint32_t k = 0; k < kTopK; ++k) {
        order[k] = k;
        idx[k] = a.topk_idx[t * kTopK + k];
      }
      for (uint32_t k = 1; k < kTopK; ++k) {
        const uint32_t ok = order[k];
        const int32_t ik = idx[ok];
        uint32_t j = k;
        while (j > 0 && ik < idx[order[j - 1]]) {
          order[j] = order[j - 1];
          --j;
        }
        order[j] = ok;
      }
      for (uint32_t k = 0; k < kTopK; ++k) weights[k] = a.topk_w[t * kTopK + order[k]];
    }
    lds_sync();
    float s = 0.f;
#pragma unroll
    for (uint32_t k = 0; k < kTopK; ++k) {
      const uint32_t slot = order[k];
      s = s + a.y[uint64_t(t * kTopK + slot) * E + c] * weights[k];
    }
    a.out[base + tid] = s + sigmoidf_(a.shared_gate[t]) * a.shared[base + tid];
    lds_sync();
  }
}

}  // namespace qwen4
