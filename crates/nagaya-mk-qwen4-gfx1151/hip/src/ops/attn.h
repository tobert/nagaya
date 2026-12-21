// SPDX-License-Identifier: MIT
// Compressed sparse attention (QSA) for the 10 full-attention layers (il % 4 == 3) of Qwen4-35B-A3B.
// 16 Q heads, 2 KV heads, head_dim 256, partial split-half RoPE over first 64 dims, 4-head / 1-KV
// indexer with block compression ratio 4 and budget 2048 (512 blocks).
#pragma once
#include <cfloat>

#include "common.h"
#include "model.h"

namespace qwen4 {

constexpr uint32_t kWavesPerBlock = kBlockThreads / kWave;  // 8

__device__ inline void rope_pair(float &a, float &b, float c, float s) {
  const float na = a * c - b * s;
  const float nb = b * c + a * s;
  a = na;
  b = nb;
}

__device__ inline int mrope_coord(const uint32_t *mrope_pos, uint32_t pos, uint32_t lane) {
  if (!mrope_pos) return int(pos);
  // Interleaved mrope_section = [11, 11, 10] across 32 rotary pairs:
  // H: lane % 3 == 1 (11 lanes), W: lane % 3 == 2 && lane < 30 (10 lanes), T: remaining 11 lanes.
  const uint32_t rem = lane % 3u;
  const uint32_t ax = (rem == 1u) ? 1u : ((rem == 2u && lane < 30u) ? 2u : 0u);
  return int(mrope_pos[uint64_t(pos) * 3u + ax]);
}

// K and V cells. With QWEN4_KV_F16=1 (`kv_f16` in the stage args) a cell value is an IEEE f16: the prep stage rounds
// each f32 value to nearest even (v_cvt_f16_f32 in the default round mode; f16 denormals are kept), and a value that
// rounds past the f16 range (|x| >= 65520), or NaN, traps: the cache never holds a clamped or infinite value (spec
// 8.5). The attend stage widens f16 to f32 exactly. The cells keep the f32 layout, [cell][2 (K, V)][2][256], at 2
// bytes a value, but a head row of 256 values is in lane order: lane l keeps its 8 values l + 32 j (j = 0..7) in
// halves 8 l + j, so a lane reads or writes its part of a row with one 16-byte access (2-byte loads were 2.4x
// slower in the attend stage), and each value meets the same query element as in the f32 path
// (formats::kv_f16_position). formats::kv_f16 models the rounding; tests/hip_kv_f16.rs compares the bits.
__device__ __attribute__((always_inline)) inline uint16_t kv_f16_bits(float x) {
  return __builtin_bit_cast(uint16_t, _Float16(x));
}

__device__ __attribute__((always_inline)) inline bool kv_f16_fits(uint16_t bits) { return (bits & 0x7c00u) != 0x7c00u; }

__device__ __attribute__((always_inline)) inline float kv_f16_value(uint16_t bits) {
  return float(__builtin_bit_cast(_Float16, bits));
}

// One f16 cell value: the rounding of `x`, or a trap past the f16 range.
__device__ __attribute__((always_inline)) inline uint32_t kv_f16_checked(float x) {
  // The empty asm makes `x` a rounded f32 value in a register. Without it the compiler can fold the last multiply
  // into the conversion (v_fma_mix, one rounding to f16 of the exact product), and the cell is then not the rounding
  // of the f32 value (tests/hip_kv_f16.rs saw 1-ulp differences in K).
  asm volatile("" : "+v"(x));
  const uint16_t bits = kv_f16_bits(x);
  if (!kv_f16_fits(bits)) QWEN4_HIP_TRAP(kTrapKvRange, kTrapFileAttn);
  return bits;
}

// put_row / get_row: the values l + 32 j of a row, for lane l. `float *` rows are plain f32 rows; `uint16_t *` rows
// are f16 head rows of 256 values in lane order (put_row rounds and traps past the f16 range; get_row widens).
template <uint32_t N>
__device__ __attribute__((always_inline)) inline void put_row(float *row, uint32_t lane, const float (&v)[N]) {
#pragma unroll
  for (uint32_t j = 0; j < N; ++j) row[lane + kWave * j] = v[j];
}

__device__ __attribute__((always_inline)) inline void put_row(uint16_t *row, uint32_t lane, const float (&v)[8]) {
  uint4 w;
  w.x = kv_f16_checked(v[0]) | (kv_f16_checked(v[1]) << 16);
  w.y = kv_f16_checked(v[2]) | (kv_f16_checked(v[3]) << 16);
  w.z = kv_f16_checked(v[4]) | (kv_f16_checked(v[5]) << 16);
  w.w = kv_f16_checked(v[6]) | (kv_f16_checked(v[7]) << 16);
  reinterpret_cast<uint4 *>(row)[lane] = w;
}

template <uint32_t N>
__device__ __attribute__((always_inline)) inline void get_row(const float *row, uint32_t lane, float (&v)[N]) {
#pragma unroll
  for (uint32_t j = 0; j < N; ++j) v[j] = row[lane + kWave * j];
}

__device__ __attribute__((always_inline)) inline void get_row(const uint16_t *row, uint32_t lane, float (&v)[8]) {
  const uint4 w = reinterpret_cast<const uint4 *>(row)[lane];
  const uint32_t q[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
  for (uint32_t j = 0; j < 4; ++j) {
    v[2 * j] = kv_f16_value(uint16_t(q[j]));
    v[2 * j + 1] = kv_f16_value(uint16_t(q[j] >> 16));
  }
}

template <uint32_t D, typename Out = float>
__device__ inline void norm_rope_lane(const float *in, Out *out, const float *gamma, uint32_t lane, uint32_t pos,
                                      const float *inv_freq, const uint32_t *mrope_pos) {
  static_assert(D % kWave == 0 && D >= model::kRopeDims, "D must be a multiple of kWave and cover the rope dims");
  constexpr uint32_t kPl = D / kWave;
  float local[kPl];
#pragma unroll
  for (uint32_t j = 0; j < kPl; ++j) local[j] = in[lane + kWave * j];
  float ss = 0.f;
#pragma unroll
  for (uint32_t j = 0; j < kPl; ++j) ss = fmaf(local[j], local[j], ss);
  ss = wave_sum(ss);
  const float r = 1.0f / sqrtf(ss / float(D) + model::kRmsEps);
#pragma unroll
  for (uint32_t j = 0; j < kPl; ++j) local[j] *= r * gamma[lane + kWave * j];
  const float freq = float(mrope_coord(mrope_pos, pos, lane)) * inv_freq[lane];
  rope_pair(local[0], local[1], cosf(freq), sinf(freq));
  put_row(out, lane, local);
}

// ---- stage 1: prep (RMSNorm+RoPE for Q/K/index-Q, cache writes for K/V/raw-index-key) ----
struct AttnPrepArgs {
  const float *q_raw;      // [T, 16*512]
  const float *k_raw;      // [T, 2*256]
  const float *v_raw;      // [T, 2*256]
  const float *iq_raw;     // [T, 4*128]
  const float *ik_raw;     // [T, 128]
  const float *q_gamma;    // [256]
  const float *k_gamma;    // [256]
  const float *idxq_gamma; // [128]
  const float *inv_freq;   // [32]
  uint32_t t, p0;
  float *q_out;            // [T, 16*256]
  float *gate_out;         // [T, 16*256]
  float *iq_out;           // [T, 4*128]
  float *kv_cache;         // [(p0+T)][2][2][256], f32 values, or f16 values when kv_f16 is 1
  float *ik_cache;         // [(p0+T)][128]
  const uint32_t *mrope_pos;  // [max][3] or null (1D fallback)
  uint32_t kv_f16;         // 1: kv_cache holds f16 values (put_row rounds, and traps past the f16 range)
};

template <typename Cell>
__device__ __attribute__((always_inline)) inline void attn_prep_kv(const AttnPrepArgs &a, uint32_t tok, uint32_t pos,
                                                                  uint32_t unit, uint32_t lane) {
  constexpr uint32_t kHd = model::kHeadDim;
  Cell *cells = reinterpret_cast<Cell *>(a.kv_cache);
  if (unit < model::kHeads + model::kKvHeads) {
    const uint32_t kh = unit - model::kHeads;
    const float *kin = a.k_raw + (uint64_t(tok) * model::kKvHeads + kh) * kHd;
    Cell *kcache = cells + ((uint64_t(pos) * 2 + 0) * model::kKvHeads + kh) * kHd;
    norm_rope_lane<kHd>(kin, kcache, a.k_gamma, lane, pos, a.inv_freq, a.mrope_pos);
  } else {
    const uint32_t vh = unit - (model::kHeads + model::kKvHeads);
    const float *vin = a.v_raw + (uint64_t(tok) * model::kKvHeads + vh) * kHd;
    Cell *vcache = cells + ((uint64_t(pos) * 2 + 1) * model::kKvHeads + vh) * kHd;
    float v[kHd / kWave];
#pragma unroll
    for (uint32_t j = 0; j < kHd / kWave; ++j) v[j] = vin[lane + kWave * j];
    put_row(vcache, lane, v);
  }
}

// 16 Q + 2 K + 2 V + 4 index-Q + 1 raw index-K = 25 units per token.
constexpr uint32_t kAttnPrepUnits = model::kHeads + model::kKvHeads + model::kKvHeads + model::kIdxHeads + 1;  // 25

__device__ inline void attn_prep_item(const AttnPrepArgs &a, uint32_t linear) {
  const uint32_t tok = linear / kAttnPrepUnits, unit = linear % kAttnPrepUnits;
  if (tok >= a.t) return;
  const uint32_t lane = thread_id() % kWave;
  const uint32_t pos = a.p0 + tok;
  constexpr uint32_t kHd = model::kHeadDim, kId = model::kIdxDim;
  if (unit < model::kHeads) {
    const uint32_t h = unit;
    const float *qin = a.q_raw + (uint64_t(tok) * model::kHeads + h) * 2 * kHd;
    float *qout = a.q_out + (uint64_t(tok) * model::kHeads + h) * kHd;
    norm_rope_lane<kHd>(qin, qout, a.q_gamma, lane, pos, a.inv_freq, a.mrope_pos);
    float *gout = a.gate_out + (uint64_t(tok) * model::kHeads + h) * kHd;
#pragma unroll
    for (uint32_t j = 0; j < kHd / kWave; ++j) gout[lane + kWave * j] = qin[kHd + lane + kWave * j];
  } else if (unit < model::kHeads + 2 * model::kKvHeads) {
    if (a.kv_f16) attn_prep_kv<uint16_t>(a, tok, pos, unit, lane);
    else attn_prep_kv<float>(a, tok, pos, unit, lane);
  } else if (unit < model::kHeads + 2 * model::kKvHeads + model::kIdxHeads) {
    const uint32_t ih = unit - (model::kHeads + 2 * model::kKvHeads);
    const float *iqin = a.iq_raw + (uint64_t(tok) * model::kIdxHeads + ih) * kId;
    float *iqout = a.iq_out + (uint64_t(tok) * model::kIdxHeads + ih) * kId;
    norm_rope_lane<kId>(iqin, iqout, a.idxq_gamma, lane, pos, a.inv_freq, a.mrope_pos);
  } else {
    const float *ikin = a.ik_raw + uint64_t(tok) * kId;
    float *ikcache = a.ik_cache + uint64_t(pos) * kId;
#pragma unroll
    for (uint32_t j = 0; j < kId / kWave; ++j) ikcache[lane + kWave * j] = ikin[lane + kWave * j];
  }
}

__device__ inline void op_attn_prep(const AttnPrepArgs &a, uint32_t wg, uint32_t nwg) {
  const uint32_t w = thread_id() / kWave;
  const uint32_t total = a.t * kAttnPrepUnits;
  const uint32_t items = (total + kWavesPerBlock - 1) / kWavesPerBlock;
  for (uint32_t it = wg; it < items; it += nwg) {
    const uint32_t linear = it * kWavesPerBlock + w;
    if (linear < total) attn_prep_item(a, linear);
  }
}

// ---- stage 2: indexer pool, score, and selection ----
struct AttnSelectArgs {
  const float *iq_out;
  const float *ik_cache;
  const float *idxk_gamma;
  const float *inv_freq;
  uint32_t t, p0;
  uint32_t budget, ratio;
  float *block_scores;      // [T][max_nb]
  float *block_scores_out;  // optional out [T][max_nb]
  int32_t *sel;             // [T][max_sel]
  uint32_t *sel_count;      // [T]
  uint32_t max_nb, max_sel, block_topk_max;
  float *pooled;            // [max_nb][128] or null
  uint32_t pool_b0;
  const uint32_t *mrope_pos;  // [max][3] or null (1D fallback)
};

__device__ __attribute__((always_inline)) inline uint32_t attn_score_key(float s) {
  uint32_t u = __float_as_uint(s);
  if (u == 0x80000000u) u = 0;
  if (u > 0x7f800000u) QWEN4_HIP_TRAP(kTrapAttnSelect, kTrapFileAttn);
  return u;
}

__device__ __attribute__((always_inline)) inline uint32_t wg_incl_scan(uint32_t v, uint32_t *wtot, uint32_t &total) {
  const uint32_t tid = thread_id(), w = tid / kWave, l = tid % kWave;
#pragma unroll
  for (uint32_t off = 1; off < kWave; off <<= 1) {
    const uint32_t u = __shfl_up(v, off, kWave);
    if (l >= off) v += u;
  }
  if (l == kWave - 1) wtot[w] = v;
  lds_sync();
  uint32_t before = 0;
  total = 0;
#pragma unroll
  for (uint32_t i = 0; i < kWavesPerBlock; ++i) {
    const uint32_t x = wtot[i];
    before += i < w ? x : 0u;
    total += x;
  }
  lds_sync();
  return v + before;
}

__device__ __attribute__((always_inline)) inline void attn_select_emit(const AttnSelectArgs &a, uint32_t t) {
  const uint32_t tid = thread_id();
  const uint32_t n_vis = a.p0 + t + 1;
  const uint32_t nb = n_vis / a.ratio;
  const float *scores = a.block_scores + uint64_t(t) * a.max_nb;
  const uint32_t tail_start = nb * a.ratio;
  const uint32_t block_topk = a.budget / a.ratio;
  const uint32_t select_count = nb < block_topk ? nb : block_topk;
  int32_t *sel = a.sel + uint64_t(t) * a.max_sel;
  uint32_t out_n;
  if (select_count == nb) {
    for (uint32_t c = tid; c < n_vis; c += kBlockThreads) sel[c] = int32_t(c);
    out_n = n_vis;
  } else {
    static_assert(kBlockThreads == 256, "one histogram bin per thread");
    uint32_t *hist = reinterpret_cast<uint32_t *>(lds_arena());
    uint32_t *wtot = hist + 256;
    uint32_t *bc = wtot + kWavesPerBlock;
    uint32_t prefix = 0, mask = 0, k = select_count, above = 0;
    if (select_count > 0) {
      for (int shift = 24; shift >= 0; shift -= 8) {
        hist[tid] = 0;
        lds_sync();
        for (uint32_t b = tid; b < nb; b += kBlockThreads) {
          const uint32_t key = attn_score_key(scores[b]);
          if ((key & mask) == prefix) atomicAdd(&hist[(key >> shift) & 255u], 1u);
        }
        lds_sync();
        const uint32_t v = hist[255u - tid];
        uint32_t total;
        const uint32_t ge = wg_incl_scan(v, wtot, total);
        if (ge >= k && ge - v < k) {
          bc[0] = 255u - tid;
          bc[1] = ge - v;
        }
        lds_sync();
        const uint32_t d = bc[0], hi = bc[1];
        above += hi;
        k -= hi;
        prefix |= d << shift;
        mask |= 255u << shift;
      }
    }
    const uint32_t K = prefix, R = k;
    uint32_t carry_gt = 0, carry_eq = 0;
    for (uint32_t c0 = 0; c0 < nb; c0 += kBlockThreads) {
      const uint32_t b = c0 + tid;
      uint32_t gt = 0, eq = 0;
      if (b < nb && select_count > 0) {
        const uint32_t key = attn_score_key(scores[b]);
        gt = key > K;
        eq = key == K;
      }
      const uint32_t flags = gt | (eq << 16);
      uint32_t total;
      const uint32_t excl = wg_incl_scan(flags, wtot, total) - flags;
      const uint32_t gt_before = carry_gt + (excl & 0xffffu), eq_before = carry_eq + (excl >> 16);
      if (gt || (eq && eq_before < R)) {
        const uint32_t slot = gt_before + (eq_before < R ? eq_before : R);
#pragma unroll
        for (uint32_t c = 0; c < 4; ++c) sel[slot * 4 + c] = int32_t(b * a.ratio + c);
      }
      carry_gt += total & 0xffffu;
      carry_eq += total >> 16;
    }
    if (select_count > 0 && (carry_gt != above || carry_eq < R)) QWEN4_HIP_TRAP(kTrapAttnSelect, kTrapFileAttn);
    out_n = select_count * 4;
    for (uint32_t c = tail_start + tid; c < n_vis; c += kBlockThreads) sel[out_n + (c - tail_start)] = int32_t(c);
    out_n += n_vis - tail_start;
  }
  if (tid == 0) a.sel_count[t] = out_n;
  for (uint32_t k = out_n + tid; k < a.max_sel; k += kBlockThreads) sel[k] = -1;
}

constexpr uint32_t kPoolPl = model::kIdxDim / kWave;

__device__ __attribute__((always_inline)) inline void attn_pool_block(const AttnSelectArgs &a, uint32_t b,
                                                                      uint32_t lane, float (&pooled)[kPoolPl]) {
  constexpr uint32_t kId = model::kIdxDim;
  const uint32_t base = b * a.ratio;
#pragma unroll
  for (uint32_t j = 0; j < kPoolPl; ++j) {
    float s = 0.f;
    for (uint32_t c = 0; c < 4; ++c) s += a.ik_cache[uint64_t(base + c) * kId + lane + kWave * j];
    pooled[j] = s * 0.25f;
  }
  float ss = 0.f;
#pragma unroll
  for (uint32_t j = 0; j < kPoolPl; ++j) ss = fmaf(pooled[j], pooled[j], ss);
  ss = wave_sum(ss);
  const float r = 1.0f / sqrtf(ss / float(kId) + model::kRmsEps);
#pragma unroll
  for (uint32_t j = 0; j < kPoolPl; ++j) pooled[j] *= r * a.idxk_gamma[lane + kWave * j];
  const float freq = float(mrope_coord(a.mrope_pos, base, lane)) * a.inv_freq[lane];
  rope_pair(pooled[0], pooled[1], cosf(freq), sinf(freq));
}

__device__ __attribute__((always_inline)) inline void attn_pooled_load(const AttnSelectArgs &a, uint32_t b,
                                                                       uint32_t lane, float (&pooled)[kPoolPl]) {
  const float *src = a.pooled + uint64_t(b) * model::kIdxDim;
#pragma unroll
  for (uint32_t j = 0; j < kPoolPl; ++j) pooled[j] = src[lane + kWave * j];
}

__device__ __attribute__((always_inline)) inline void attn_score_block(const AttnSelectArgs &a, uint32_t t, uint32_t b,
                                                                       uint32_t lane) {
  float *scores = a.block_scores + uint64_t(t) * a.max_nb;
  constexpr uint32_t kId = model::kIdxDim;
  float pooled[kPoolPl];
  if (a.pooled) attn_pooled_load(a, b, lane, pooled);
  else attn_pool_block(a, b, lane, pooled);

  float score = 0.f;
  for (uint32_t h = 0; h < model::kIdxHeads; ++h) {
    const float *q = a.iq_out + (uint64_t(t) * model::kIdxHeads + h) * kId;
    float dot = 0.f;
#pragma unroll
    for (uint32_t j = 0; j < kPoolPl; ++j) dot = fmaf(q[lane + kWave * j], pooled[j], dot);
    dot = wave_sum(dot);
    score += fmaxf(dot, 0.f);
  }
  score *= 1.0f / sqrtf(float(kId));
  if (lane == 0) scores[b] = score;
}

__device__ __attribute__((always_inline)) inline void attn_select_item(const AttnSelectArgs &a, uint32_t t) {
  const uint32_t w = thread_id() / kWave, lane = thread_id() % kWave;
  const uint32_t n_vis = a.p0 + t + 1;
  const uint32_t nb = n_vis / a.ratio;
  float *scores = a.block_scores + uint64_t(t) * a.max_nb;
  for (uint32_t b = w; b < nb; b += kWavesPerBlock) attn_score_block(a, t, b, lane);
  __syncthreads();
  if (a.block_scores_out) {
    float *out = a.block_scores_out + uint64_t(t) * a.max_nb;
    for (uint32_t b = thread_id(); b < nb; b += kBlockThreads) out[b] = scores[b];
  }
  __syncthreads();
  attn_select_emit(a, t);
}

__device__ __attribute__((always_inline)) inline void op_attn_select(const AttnSelectArgs &a, uint32_t wg,
                                                                     uint32_t nwg) {
  for (uint32_t t = wg; t < a.t; t += nwg) attn_select_item(a, t);
}

constexpr uint32_t kScoreRange = 32;
__host__ __device__ inline uint32_t attn_score_ranges(const AttnSelectArgs &a) {
  return ((a.p0 + a.t) / a.ratio + kScoreRange - 1) / kScoreRange;
}

__device__ __attribute__((always_inline)) inline void op_attn_score(const AttnSelectArgs &a, uint32_t wg,
                                                                    uint32_t nwg) {
  const uint32_t w = thread_id() / kWave, lane = thread_id() % kWave;
  const uint32_t nr = attn_score_ranges(a);
  const uint32_t items = a.t * nr;
  for (uint32_t i = wg; i < items; i += nwg) {
    const uint32_t t = i / nr, r0 = (i % nr) * kScoreRange;
    const uint32_t nb = (a.p0 + t + 1) / a.ratio;
    const uint32_t end = r0 + kScoreRange < nb ? r0 + kScoreRange : nb;
    for (uint32_t b = r0 + w; b < end; b += kWavesPerBlock) attn_score_block(a, t, b, lane);
  }
}

__device__ __attribute__((always_inline)) inline void op_attn_emit(const AttnSelectArgs &a, uint32_t wg,
                                                                   uint32_t nwg) {
  for (uint32_t t = wg; t < a.t; t += nwg) {
    lds_sync();
    attn_select_emit(a, t);
  }
}

__host__ __device__ inline uint32_t attn_pool_blocks(const AttnSelectArgs &a) {
  const uint32_t total = (a.p0 + a.t) / a.ratio;
  if (a.pool_b0 > total) QWEN4_HIP_TRAP(kTrapBadArgs, kTrapFileAttn);
  return total - a.pool_b0;
}

__device__ __attribute__((always_inline)) inline void op_attn_pool(const AttnSelectArgs &a, uint32_t wg,
                                                                   uint32_t nwg) {
  const uint32_t w = thread_id() / kWave, lane = thread_id() % kWave;
  const uint32_t n = attn_pool_blocks(a), items = (n + kWavesPerBlock - 1) / kWavesPerBlock;
  for (uint32_t i = wg; i < items; i += nwg) {
    const uint32_t k = i * kWavesPerBlock + w;
    if (k >= n) continue;
    const uint32_t b = a.pool_b0 + k;
    float pooled[kPoolPl];
    attn_pool_block(a, b, lane, pooled);
#pragma unroll
    for (uint32_t j = 0; j < kPoolPl; ++j) a.pooled[uint64_t(b) * model::kIdxDim + lane + kWave * j] = pooled[j];
  }
}

// ---- stage 3: flash-decoding attention over selected cells ----
struct AttnAttendArgs {
  const float *q_out;        // [T, 16*256]
  const float *gate_out;     // [T, 16*256]
  const float *kv_cache;     // [(p0+T)][2][2][256], f32 values, or f16 values when kv_f16 is 1
  const int32_t *sel;        // [T][max_sel]
  const uint32_t *sel_count; // [T]
  uint32_t t, max_sel;
  float *attn_out;           // [T, 16*256]
  uint32_t kv_f16;           // 1: kv_cache holds f16 values (get_row widens them exactly)
};

constexpr uint32_t kAttnSlices = kWavesPerBlock;  // 8
__device__ __attribute__((always_inline)) inline uint32_t attn_slice_lo(uint32_t s, uint32_t n) {
  return s * n / kAttnSlices;
}

template <uint32_t kH, typename Cell>
__device__ __attribute__((always_inline)) inline void attn_slice(const AttnAttendArgs &a, const int32_t *sel,
                                                                 uint32_t len,
                                                                 const float (&qlocal)[kH][model::kHeadDim / kWave],
                                                                 uint32_t kvh, uint32_t lane, float (&m)[kH],
                                                                 float (&l)[kH],
                                                                 float (&acc)[kH][model::kHeadDim / kWave]) {
  constexpr uint32_t kHd = model::kHeadDim;
  constexpr uint32_t kPl = kHd / kWave;
  const float scale = 1.0f / sqrtf(float(kHd));
#pragma unroll
  for (uint32_t hh = 0; hh < kH; ++hh) {
    m[hh] = -FLT_MAX;
    l[hh] = 0.f;
  }
  const Cell *kv_base = reinterpret_cast<const Cell *>(a.kv_cache);
  const auto kv_row = [&](int32_t cell, uint32_t kv) {
    return kv_base + ((uint64_t(cell) * 2 + kv) * model::kKvHeads + kvh) * kHd;
  };
  int32_t cells = sel[lane < len ? lane : 0];
  float kn[kPl], vn[kPl];
  {
    const int32_t c0 = __shfl(cells, 0, kWave);
    get_row(kv_row(c0, 0), lane, kn);
    get_row(kv_row(c0, 1), lane, vn);
  }
  for (uint32_t i = 0; i < len; ++i) {
    float kc[kPl], vc[kPl];
#pragma unroll
    for (uint32_t j = 0; j < kPl; ++j) {
      kc[j] = kn[j];
      vc[j] = vn[j];
    }
    if (i + 1 < len) {
      if ((i + 1) % kWave == 0) {
        const uint32_t e = i + 1 + lane;
        cells = sel[e < len ? e : i + 1];
      }
      const int32_t cn = __shfl(cells, (i + 1) % kWave, kWave);
      get_row(kv_row(cn, 0), lane, kn);
      get_row(kv_row(cn, 1), lane, vn);
    }
#pragma unroll
    for (uint32_t hh = 0; hh < kH; ++hh) {
      float dot = 0.f;
#pragma unroll
      for (uint32_t j = 0; j < kPl; ++j) dot = fmaf(qlocal[hh][j], kc[j], dot);
      dot = wave_sum(dot) * scale;
      const float new_m = fmaxf(m[hh], dot);
      const float corr = expf(m[hh] - new_m);
      const float p = expf(dot - new_m);
      l[hh] = l[hh] * corr + p;
#pragma unroll
      for (uint32_t j = 0; j < kPl; ++j) acc[hh][j] = acc[hh][j] * corr + p * vc[j];
      m[hh] = new_m;
    }
  }
}

template <uint32_t kH>
__device__ __attribute__((always_inline)) inline void attn_attend_item(const AttnAttendArgs &a, uint32_t tok,
                                                                       uint32_t h0) {
  const uint32_t tid = thread_id(), w = tid / kWave, lane = tid % kWave;
  constexpr uint32_t kHd = model::kHeadDim;
  constexpr uint32_t kPl = kHd / kWave;
  constexpr uint32_t kGroup = model::kHeads / model::kKvHeads;  // 8
  static_assert(kGroup % kH == 0, "an item's heads share one KV head");
  static_assert(kBlockThreads == kHd, "the merge maps one thread to one output element");
  static_assert(kAttnSlices * (kHd + 2) * sizeof(float) <= kLdsArenaBytes, "slice partials fit the arena");
  const uint32_t kvh = h0 / kGroup;
  float *part = reinterpret_cast<float *>(lds_arena());
  float *pm = part + kAttnSlices * kHd;
  float *pl = pm + kAttnSlices;

  const uint32_t n_sel = a.sel_count[tok];
  if (n_sel == 0) QWEN4_HIP_TRAP(kTrapAttnNoSel, kTrapFileAttn);
  const int32_t *sel = a.sel + uint64_t(tok) * a.max_sel;

  const uint32_t lo = attn_slice_lo(w, n_sel), hi = attn_slice_lo(w + 1, n_sel);
  float m[kH] = {}, l[kH] = {}, acc[kH][kPl] = {};
  if (lo < hi) {
    float qlocal[kH][kPl];
#pragma unroll
    for (uint32_t hh = 0; hh < kH; ++hh) {
      const float *q = a.q_out + (uint64_t(tok) * model::kHeads + h0 + hh) * kHd;
#pragma unroll
      for (uint32_t j = 0; j < kPl; ++j) qlocal[hh][j] = q[lane + kWave * j];
    }
    if (a.kv_f16) attn_slice<kH, uint16_t>(a, sel + lo, hi - lo, qlocal, kvh, lane, m, l, acc);
    else attn_slice<kH, float>(a, sel + lo, hi - lo, qlocal, kvh, lane, m, l, acc);
  }
#pragma unroll
  for (uint32_t hh = 0; hh < kH; ++hh) {
    if (lo < hi) {
#pragma unroll
      for (uint32_t j = 0; j < kPl; ++j) part[w * kHd + lane + kWave * j] = acc[hh][j];
      if (lane == 0) {
        pm[w] = m[hh];
        pl[w] = l[hh];
      }
    }
    lds_sync();
    float mx = -FLT_MAX;
    for (uint32_t s = 0; s < kAttnSlices; ++s)
      if (attn_slice_lo(s, n_sel) < attn_slice_lo(s + 1, n_sel)) mx = fmaxf(mx, pm[s]);
    float L = 0.f, A = 0.f;
    for (uint32_t s = 0; s < kAttnSlices; ++s) {
      if (attn_slice_lo(s, n_sel) == attn_slice_lo(s + 1, n_sel)) continue;
      const float c = expf(pm[s] - mx);
      L = L + c * pl[s];
      A = A + c * part[s * kHd + tid];
    }
    const uint64_t o = (uint64_t(tok) * model::kHeads + h0 + hh) * kHd + tid;
    a.attn_out[o] = (A / L) * (1.0f / (1.0f + expf(-a.gate_out[o])));
    lds_sync();
  }
}

constexpr uint32_t kAttnHeadsPerWave = 4;
__device__ __attribute__((always_inline)) inline void op_attn_attend(const AttnAttendArgs &a, uint32_t wg,
                                                                     uint32_t nwg) {
  if (a.t == 1) {
    for (uint32_t it = wg; it < model::kHeads; it += nwg) attn_attend_item<1>(a, 0, it);
  } else {
    constexpr uint32_t kPer = model::kHeads / kAttnHeadsPerWave;
    const uint32_t total = a.t * kPer;
    for (uint32_t it = wg; it < total; it += nwg)
      attn_attend_item<kAttnHeadsPerWave>(a, it / kPer, (it % kPer) * kAttnHeadsPerWave);
  }
}

}  // namespace qwen4
