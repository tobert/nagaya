// SPDX-License-Identifier: MIT
// Check kernel for the INT8_G128 matmul of the 8-bit lm_head (tests/hip_int8_head.rs): runs op_mm on host-given
// codes, scales and activations, so a test can compare every output bit with host::int8_g128_dot. Own TU (one
// kernel per TU rule).
#include "mm.h"

namespace qwen4 {
namespace {

__global__ void __launch_bounds__(kBlockThreads) k_mm_int8_check(MmArgs a) { op_mm(a, blockIdx.x, gridDim.x); }

}  // namespace
}  // namespace qwen4

// y[t, n] = op_mm(INT8_G128) of codes [n, 2048] (int8), scales [n, 16] (f16 bits) and x [t, 2048] (f32), on `grid`
// workgroups. Returns 0, or the first HIP error.
extern "C" int qwen4_mm_int8_check(const uint8_t *codes, const uint16_t *scales, uint32_t n, const float *x,
                                   uint32_t t, float *y, uint32_t grid) {
  using namespace qwen4;
  const size_t wb = size_t(n) * kI8K, sb = size_t(n) * (kI8K / 128) * 2, xb = size_t(t) * kI8K * 4;
  const size_t yb = size_t(t) * n * 4;
  uint8_t *d = nullptr;
  hipError_t e = hipMalloc(&d, wb + sb + xb + yb);
  if (e != hipSuccess) return int(e);
  uint8_t *dw = d, *ds = d + wb, *dx = ds + sb, *dy = dx + xb;
  e = hipMemcpy(dw, codes, wb, hipMemcpyHostToDevice);
  if (e == hipSuccess) e = hipMemcpy(ds, scales, sb, hipMemcpyHostToDevice);
  if (e == hipSuccess) e = hipMemcpy(dx, x, xb, hipMemcpyHostToDevice);
  if (e == hipSuccess) e = hipMemset(dy, 0xff, yb);
  if (e == hipSuccess) {
    MmArgs a{};
    a.type = wtype::INT8_G128;
    a.w = dw;
    a.scales = reinterpret_cast<const float *>(ds);
    a.ldw = kI8K;
    a.n = n;
    a.k = kI8K;
    a.t = t;
    a.x = reinterpret_cast<const float *>(dx);
    a.ldx = kI8K;
    a.y = reinterpret_cast<float *>(dy);
    a.ldy = n;
    a.xin = kXinPlain;
    a.yout = kYoutPlain;
    k_mm_int8_check<<<grid, kBlockThreads>>>(a);
    e = hipGetLastError();
  }
  if (e == hipSuccess) e = hipMemcpy(y, dy, yb, hipMemcpyDeviceToHost);
  const hipError_t f = hipFree(d);
  return int(e != hipSuccess ? e : f);
}
