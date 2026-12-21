// SPDX-License-Identifier: MIT
// In-place bf16 rounding of a Qwen4 context's GDN recurrent state (30 layers x 32 heads x 128 x 128).
// Lives in its own TU (one kernel per TU rule on gfx1151).
#include "engine.h"

namespace qwen4 {

using namespace model;

namespace {

constexpr uint32_t kRoundBlock = 256, kRoundGrid = 1024;
constexpr uint32_t kNoBad = 0xffffffffu;

__global__ void __launch_bounds__(kRoundBlock) k_round_bf16(uint32_t *s, uint32_t n, uint32_t *bad, uint32_t *n_bad) {
  for (uint32_t i = blockIdx.x * kRoundBlock + threadIdx.x; i < n; i += gridDim.x * kRoundBlock) {
    const uint32_t u = s[i];
    const uint32_t r = (u + 0x7fffu + ((u >> 16) & 1u)) & 0xffff0000u;
    if ((u & 0x7f800000u) == 0x7f800000u || (r & 0x7f800000u) == 0x7f800000u) {
      atomicMin(bad, i);
      atomicAdd(n_bad, 1u);
      continue;
    }
    s[i] = r;
  }
}

}  // namespace

void Engine::round_gdn_bf16(Context *c) {
  if (c->poisoned)
    QWEN4_HIP_DIE("qwen4 round_gdn_bf16 of a poisoned context (%u tokens): its state is half-written", c->n);
  constexpr uint64_t kGdnLayers = 30;
  const uint64_t n = kGdnLayers * kGdnVHeads * kGdnKDim * kGdnVDim;
  static_assert(kGdnLayers * kGdnVHeads * kGdnKDim * kGdnVDim < kNoBad, "index fits below sentinel");
  uint32_t *flag = nullptr;
  QWEN4_HIP_CHECK(hipMalloc(&flag, 2 * sizeof(uint32_t)));
  const uint32_t init[2] = {kNoBad, 0};
  QWEN4_HIP_CHECK(hipMemcpy(flag, init, sizeof(init), hipMemcpyHostToDevice));
  k_round_bf16<<<kRoundGrid, kRoundBlock>>>(reinterpret_cast<uint32_t *>(c->gdn_state), uint32_t(n), flag, flag + 1);
  QWEN4_HIP_CHECK(hipGetLastError());
  uint32_t got[2];
  QWEN4_HIP_CHECK(hipMemcpy(got, flag, sizeof(got), hipMemcpyDeviceToHost));
  QWEN4_HIP_CHECK(hipFree(flag));
  if (got[0] == kNoBad && got[1] == 0) return;
  if (got[0] == kNoBad || got[1] == 0)
    QWEN4_HIP_DIE("qwen4 round_gdn_bf16: inconsistent report (index %u, count %u)", got[0], got[1]);
  uint32_t u = 0;
  QWEN4_HIP_CHECK(hipMemcpy(&u, reinterpret_cast<uint32_t *>(c->gdn_state) + got[0], sizeof(u), hipMemcpyDeviceToHost));
  float f;
  memcpy(&f, &u, sizeof(f));
  const uint32_t i = got[0], v = i % kGdnVDim, k = (i / kGdnVDim) % kGdnKDim,
                 h = (i / (kGdnVDim * kGdnKDim)) % kGdnVHeads, gl = i / (kGdnVDim * kGdnKDim * kGdnVHeads);
  QWEN4_HIP_DIE(
      "qwen4 round_gdn_bf16: gdn_state[%u][%u][%u][%u] (GDN layer %u = model layer %u, head %u, index %u) is 0x%08x "
      "(%g): %s (%u elements; %u tokens)",
      gl, h, k, v, gl, gl + gl / 3, h, i, u, double(f),
      (u & 0x7f800000u) == 0x7f800000u ? "not finite" : "rounds to infinity in bf16", got[1], c->n);
}

}  // namespace qwen4
