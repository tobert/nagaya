// SPDX-License-Identifier: MIT
// Check kernel for the FP8 weight expansion of the routed-expert matmul (tests/hip_fp8_expand.rs): converts all 256
// E4M3FN codes with the per-byte reference and with the packed conversion. Own TU (one kernel per TU rule).
#include "mm.h"

namespace qwen4 {
namespace {

constexpr uint32_t kCodes = 256;

// Thread i converts codes 4i..4i+3. out[0..256): reference f16 bits; out[256..512): packed f16 bits.
__global__ void __launch_bounds__(kCodes / 4) k_fp8_expand_check(uint16_t *out) {
  const uint32_t i = threadIdx.x;
  const uint32_t w = (4 * i) | ((4 * i + 1) << 8) | ((4 * i + 2) << 16) | ((4 * i + 3) << 24);
  union {
    _Float16 h;
    uint16_t u;
  } r;
#pragma unroll
  for (uint32_t b = 0; b < 4; ++b) {
    r.h = fp8_e4m3_to_f16_weight(uint8_t(w >> (8 * b)));
    out[4 * i + b] = r.u;
  }
  uint32_t lo, hi;
  fp8x4_to_f16x4_weight(w, lo, hi);
  out[kCodes + 4 * i] = uint16_t(lo);
  out[kCodes + 4 * i + 1] = uint16_t(lo >> 16);
  out[kCodes + 4 * i + 2] = uint16_t(hi);
  out[kCodes + 4 * i + 3] = uint16_t(hi >> 16);
}

}  // namespace
}  // namespace qwen4

// Writes 512 f16 bit patterns to host `out` (see k_fp8_expand_check). Returns 0, or the first HIP error.
extern "C" int qwen4_fp8_expand_check(uint16_t *out) {
  using namespace qwen4;
  uint16_t *d = nullptr;
  hipError_t e = hipMalloc(&d, 2 * kCodes * sizeof(uint16_t));
  if (e != hipSuccess) return int(e);
  k_fp8_expand_check<<<1, kCodes / 4>>>(d);
  e = hipGetLastError();
  if (e == hipSuccess) e = hipMemcpy(out, d, 2 * kCodes * sizeof(uint16_t), hipMemcpyDeviceToHost);
  const hipError_t f = hipFree(d);
  return int(e != hipSuccess ? e : f);
}
