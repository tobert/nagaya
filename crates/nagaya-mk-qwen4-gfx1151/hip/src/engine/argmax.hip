// SPDX-License-Identifier: MIT
// Device argmax + f64 online-softmax confidence over a single logits row (used by MTP draft steps).
// Own TU (one kernel per TU) so k_mega VGPR/LDS budgets stay untouched.
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>

#include "engine.h"

namespace qwen4 {

namespace {

constexpr uint32_t kArgmaxGrid = 80;
constexpr uint32_t kArgmaxBlock = 256;
constexpr uint32_t kArgmaxWaves = kArgmaxBlock / 32;

struct ArgmaxPart {
  double sum;
  float max_val;
  uint32_t max_id;
  uint32_t bad;
  uint32_t pad;
};
static_assert(sizeof(ArgmaxPart) == 24);

__device__ __host__ inline void combine_part(float &bv, uint32_t &bi, double &sum, uint32_t &bad, float obv,
                                             uint32_t obi, double osum, uint32_t obad) {
  bad |= obad;
  if (obi == UINT32_MAX) return;
  if (bi == UINT32_MAX) {
    bv = obv;
    bi = obi;
    sum = osum;
  } else if (obv > bv || (obv == bv && obi < bi)) {
    sum = sum * exp(double(bv) - double(obv)) + osum;
    bv = obv;
    bi = obi;
  } else {
    sum = sum + osum * exp(double(obv) - double(bv));
  }
}

__device__ inline double shfl_xor_f64(double v, int off) {
  const int lo = __shfl_xor(__double2loint(v), off, 32);
  const int hi = __shfl_xor(__double2hiint(v), off, 32);
  return __hiloint2double(hi, lo);
}

__global__ void __launch_bounds__(kArgmaxBlock)
    k_argmax_part(const float *__restrict__ logits, uint32_t n, ArgmaxPart *__restrict__ out) {
  __shared__ ArgmaxPart ws[kArgmaxWaves];
  const uint32_t tid = threadIdx.x;
  const uint32_t stride = gridDim.x * kArgmaxBlock;
  float bv = -INFINITY;
  uint32_t bi = UINT32_MAX;
  double sum = 0.0;
  uint32_t bad = 0;

  for (uint32_t idx = blockIdx.x * kArgmaxBlock + tid; idx < n; idx += stride) {
    const float v = logits[idx];
    if (!isfinite(v)) {
      bad = 1;
    } else if (bi == UINT32_MAX || v > bv || (v == bv && idx < bi)) {
      if (bi != UINT32_MAX) sum = sum * exp(double(bv) - double(v));
      bv = v;
      bi = idx;
      sum += 1.0;
    } else {
      sum += exp(double(v) - double(bv));
    }
  }

#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float obv = __shfl_xor(bv, off, 32);
    const uint32_t obi = __shfl_xor(bi, off, 32);
    const double osum = shfl_xor_f64(sum, off);
    const uint32_t obad = __shfl_xor(bad, off, 32);
    combine_part(bv, bi, sum, bad, obv, obi, osum, obad);
  }
  if ((tid & 31u) == 0) {
    ws[tid >> 5] = ArgmaxPart{sum, bv, bi, bad, 0};
  }
  __syncthreads();
  if (tid == 0) {
    float gb = -INFINITY;
    uint32_t gi = UINT32_MAX;
    double gs = 0.0;
    uint32_t gbad = 0;
#pragma unroll
    for (uint32_t w = 0; w < kArgmaxWaves; ++w) {
      combine_part(gb, gi, gs, gbad, ws[w].max_val, ws[w].max_id, ws[w].sum, ws[w].bad);
    }
    out[blockIdx.x] = ArgmaxPart{gs, gb, gi, gbad, 0};
  }
}

}  // namespace

}  // namespace qwen4

extern "C" int qwen4_argmax_conf(const float *logits, uint32_t n, void *part_buf, uint32_t *out_tok, float *out_conf) {
  if (n == 0 || logits == nullptr || part_buf == nullptr || out_tok == nullptr || out_conf == nullptr) return 1;
  auto *parts = static_cast<qwen4::ArgmaxPart *>(part_buf);
  qwen4::k_argmax_part<<<qwen4::kArgmaxGrid, qwen4::kArgmaxBlock>>>(logits, n, parts);
  QWEN4_HIP_CHECK(hipGetLastError());
  qwen4::ArgmaxPart h[qwen4::kArgmaxGrid];
  QWEN4_HIP_CHECK(hipMemcpy(h, parts, sizeof(h), hipMemcpyDeviceToHost));
  float gb = -INFINITY;
  uint32_t gi = UINT32_MAX;
  double gs = 0.0;
  uint32_t gbad = 0;
  for (uint32_t i = 0; i < qwen4::kArgmaxGrid; ++i) {
    qwen4::combine_part(gb, gi, gs, gbad, h[i].max_val, h[i].max_id, h[i].sum, h[i].bad);
  }
  if (gbad != 0 || gi == UINT32_MAX || !(gs > 0.0) || !std::isfinite(gs)) return 1;
  *out_tok = gi;
  *out_conf = static_cast<float>(std::clamp(1.0 / gs, 0.0, 1.0));
  return 0;
}
