// SPDX-License-Identifier: MIT
// Device control-vector op for Qwen4 (add/ablate/clamp on 8192-wide residual rows).
// Bit-exact against the host 8-lane dot order (__fmul_rn / __fadd_rn, no FMA). Own TU (one kernel per TU).
#include "engine.h"

namespace qwen4 {

namespace {

constexpr uint32_t kControlBlock = 64;
constexpr uint32_t kControlLanes = 8;
constexpr uint32_t kControlWidth = model::kHcDim;
static_assert(kControlWidth == 8192, "Qwen4 residual row: 4 streams x 2048");
static_assert(kControlWidth % kControlLanes == 0, "lanes split the row evenly");

constexpr uint32_t kOpAdd = 0, kOpAblate = 1, kOpClamp = 2;

__global__ void __launch_bounds__(kControlBlock)
    k_control(float *h, const float *v, float norm, uint32_t op, float strength) {
  float *row = h + size_t(blockIdx.x) * kControlWidth;
  float c = strength;
  if (op != kOpAdd) {
    float s[kControlLanes] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (uint32_t j = 0; j < kControlWidth; j += kControlLanes) {
#pragma unroll
      for (uint32_t k = 0; k < kControlLanes; ++k) s[k] = __fadd_rn(s[k], __fmul_rn(row[j + k], v[j + k]));
    }
    const float dot = __fadd_rn(__fadd_rn(__fadd_rn(s[0], s[1]), __fadd_rn(s[2], s[3])),
                                __fadd_rn(__fadd_rn(s[4], s[5]), __fadd_rn(s[6], s[7])));
    const float along = __fdiv_rn(dot, norm);
    c = op == kOpAblate ? __fdiv_rn(__fmul_rn(-strength, along), norm) : __fdiv_rn(__fsub_rn(strength, along), norm);
  }
  __syncthreads();
  for (uint32_t j = threadIdx.x; j < kControlWidth; j += kControlBlock) row[j] = __fadd_rn(row[j], __fmul_rn(c, v[j]));
}

}  // namespace

void control_apply(float *h, uint32_t rows, const float *v, float sum_squares, uint32_t op, float strength) {
  if (rows == 0 || rows > model::kMaxPassTokens)
    QWEN4_HIP_DIE("qwen4 control_apply: %u rows: want 1 to %u", rows, model::kMaxPassTokens);
  if (op > kOpClamp) QWEN4_HIP_DIE("qwen4 control_apply: op %u: want 0 to 2", op);
  if (!(sum_squares > 0.f)) QWEN4_HIP_DIE("qwen4 control_apply: sum_squares %g is not above 0", sum_squares);
  k_control<<<rows, kControlBlock>>>(h, v, __builtin_sqrtf(sum_squares), op, strength);
  QWEN4_HIP_CHECK(hipGetLastError());
  QWEN4_HIP_CHECK(hipDeviceSynchronize());
}

}  // namespace qwen4
