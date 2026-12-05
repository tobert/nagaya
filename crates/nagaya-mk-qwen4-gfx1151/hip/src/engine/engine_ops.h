// SPDX-License-Identifier: MIT
// Small engine ops: BF16 token embedding lookup, x4 stream repeat, PLE gate, PLE dilated conv, residual add.
#pragma once
#include "common.h"
#include "model.h"
#include "small.h"

namespace qwen4 {

// out[t, :] = bf16_to_f32(W[ids[t], :]), item = one 32-value unit (64 B = 4 x uint4).
struct EmbedArgs {
  const uint8_t *w;  // [VOCAB, K] BF16
  uint64_t ldw;      // 2 * K bytes
  uint32_t k;
  const int32_t *ids;
  uint32_t t;
  float *out;        // [T, K]
};

__device__ inline void op_embed(const EmbedArgs &a, uint32_t wg, uint32_t nwg) {
  const uint32_t units = a.k / 32, n = a.t * units;
  for (uint32_t i = wg * kBlockThreads + thread_id(); i < n; i += nwg * kBlockThreads) {
    const uint32_t t = i / units, u = i % units;
    const uint4 *src = reinterpret_cast<const uint4 *>(a.w + uint64_t(a.ids[t]) * a.ldw + uint64_t(u) * 64);
    float *o = a.out + uint64_t(t) * a.k + uint64_t(u) * 32;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const uint4 v = src[j];
      const uint32_t d[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        o[8 * j + 2 * e] = __uint_as_float(d[e] << 16);
        o[8 * j + 2 * e + 1] = __uint_as_float(d[e] & 0xffff0000u);
      }
    }
  }
}

struct Repeat4Args {
  const float *e;
  float *h;
  uint32_t t, d;
};

__device__ inline void op_repeat4(const Repeat4Args &a, uint32_t wg, uint32_t nwg) {
  const uint32_t n = a.t * 4 * a.d;
  for (uint32_t i = wg * kBlockThreads + thread_id(); i < n; i += nwg * kBlockThreads) {
    const uint32_t t = i / (4 * a.d), c = i % a.d;
    a.h[i] = a.e[uint64_t(t) * a.d + c];
  }
}

struct PleGateArgs {
  const float *kn, *qn;  // [T, 4E]
  const float *pv;       // [T, E]
  float *gv;             // [T, 4E]
  uint32_t t, e;
};

__device__ inline void op_ple_gate(const PleGateArgs &a, uint32_t wg, uint32_t nwg) {
  __shared__ float scratch[kBlockThreads / kWave];
  for (uint32_t it = wg; it < a.t * 4; it += nwg) {
    const uint32_t t = it / 4, s = it % 4;
    const uint64_t base = uint64_t(t) * 4 * a.e + uint64_t(s) * a.e;
    float acc = 0.f;
    for (uint32_t c = thread_id(); c < a.e; c += kBlockThreads) acc = fmaf(a.kn[base + c], a.qn[base + c], acc);
    float g = block_sum(acc, scratch) / sqrtf(float(a.e));
    const float sg = g > 0.f ? 1.f : (g < 0.f ? -1.f : 0.f);
    g = sqrtf(fmaxf(fabsf(g), 1e-6f)) * sg;
    const float gate = sigmoidf_(g);
    for (uint32_t c = thread_id(); c < a.e; c += kBlockThreads) a.gv[base + c] = gate * a.pv[uint64_t(t) * a.e + c];
  }
}

struct PleConvArgs {
  const float *x;  // [T, C]
  float *state;    // [9, C]
  const float *w;  // [C, 4]
  float *y;        // [T, C]
  uint32_t t, c;
  float *snap_out;      // optional verify rewind snapshots (nullptr on normal passes)
  uint64_t snap_stride; // float stride between consecutive per-token snapshot slots
};

__device__ inline void op_ple_conv(const PleConvArgs &a, uint32_t wg, uint32_t nwg) {
  constexpr uint32_t S = 9;
  for (uint32_t c = wg * kBlockThreads + thread_id(); c < a.c; c += nwg * kBlockThreads) {
    auto xp = [&](uint32_t i) -> float {
      return i < S ? a.state[uint64_t(i) * a.c + c] : a.x[uint64_t(i - S) * a.c + c];
    };
    const float w0 = a.w[c * 4 + 0], w1 = a.w[c * 4 + 1], w2 = a.w[c * 4 + 2], w3 = a.w[c * 4 + 3];
    for (uint32_t t = 0; t < a.t; ++t) {
      float s = w0 * xp(t);
      s = fmaf(w1, xp(t + 3), s);
      s = fmaf(w2, xp(t + 6), s);
      s = fmaf(w3, xp(t + 9), s);
      a.y[uint64_t(t) * a.c + c] = siluf_(s);
      if (a.snap_out != nullptr && t + 1 < a.t) {
        float *sn = a.snap_out + uint64_t(t) * a.snap_stride;
        for (uint32_t i = 0; i < S; ++i) sn[uint64_t(i) * a.c + c] = xp(t + 1 + i);
      }
    }
    float keep[S];
    for (uint32_t i = 0; i < S; ++i) keep[i] = xp(a.t + i);
    for (uint32_t i = 0; i < S; ++i) a.state[uint64_t(i) * a.c + c] = keep[i];
  }
}

struct AddArgs {
  float *h;
  const float *a, *b;
  uint32_t n;
};

__device__ inline void op_add(const AddArgs &a, uint32_t wg, uint32_t nwg) {
  for (uint32_t i = wg * kBlockThreads + thread_id(); i < a.n; i += nwg * kBlockThreads)
    a.h[i] = a.h[i] + (a.a[i] + a.b[i]);
}

// Broadcast-add [T, 4, E] + [T, 1, E] -> [T, 4, E] (used by MTP pre-FC fusion: fc_hidden(h) + bcast(fc_embedding(e))).
struct BcastAddArgs {
  float *out;
  const float *a;  // [T, 4 * E]
  const float *b;  // [T, E]
  uint32_t t, e;
};

__device__ inline void op_bcast_add(const BcastAddArgs &a, uint32_t wg, uint32_t nwg) {
  const uint32_t n = a.t * 4 * a.e;
  for (uint32_t i = wg * kBlockThreads + thread_id(); i < n; i += nwg * kBlockThreads) {
    const uint32_t row = i / (4 * a.e), col = i % a.e;
    a.out[i] = a.a[i] + a.b[uint64_t(row) * a.e + col];
  }
}

}  // namespace qwen4
