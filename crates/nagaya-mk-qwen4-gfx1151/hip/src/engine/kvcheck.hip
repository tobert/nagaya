// SPDX-License-Identifier: MIT
// Check kernel for the f16 K and V cells of QWEN4_KV_F16=1 (tests/hip_kv_f16.rs): runs the conversions of attn.h on
// host-given values, and op_attn_prep and op_attn_attend on host-given inputs with f32 and with f16 cells, so a test
// can compare every bit with the host model (formats::kv_f16, formats::f16_to_f32). Own TU (one kernel per TU rule):
// one kernel, and `op` selects the work.
#include "attn.h"

namespace qwen4 {
namespace {

constexpr uint32_t kOpConvert = 0, kOpPrep = 1, kOpAttend = 2;

struct KvCheckArgs {
  uint32_t op;
  uint32_t n;            // kOpConvert: count of `x`
  const float *x;        // kOpConvert: [n] f32 values to round
  uint16_t *bits;        // kOpConvert: [n] kv_f16_bits(x)
  uint32_t *wide;        // kOpConvert: [65536] f32 bits of kv_f16_value(i)
  AttnPrepArgs prep;     // kOpPrep
  AttnAttendArgs attend; // kOpAttend
};

__global__ void __launch_bounds__(kBlockThreads) k_kv_f16_check(KvCheckArgs a) {
  if (a.op == kOpConvert) {
    for (uint32_t i = blockIdx.x * kBlockThreads + threadIdx.x; i < 65536u; i += gridDim.x * kBlockThreads) {
      if (i < a.n) a.bits[i] = kv_f16_bits(a.x[i]);
      a.wide[i] = __float_as_uint(kv_f16_value(uint16_t(i)));
    }
  } else if (a.op == kOpPrep) {
    op_attn_prep(a.prep, blockIdx.x, gridDim.x);
  } else {
    op_attn_attend(a.attend, blockIdx.x, gridDim.x);
  }
}

hipError_t launch(const KvCheckArgs &a, uint32_t grid) {
  k_kv_f16_check<<<grid, kBlockThreads>>>(a);
  hipError_t e = hipGetLastError();
  if (e == hipSuccess) e = hipDeviceSynchronize();
  return e;
}

// One device buffer of `bytes` bytes, zeroed, or filled from `host` when it is not null.
hipError_t buffer(void **d, size_t bytes, const void *host) {
  hipError_t e = hipMalloc(d, bytes);
  if (e != hipSuccess) return e;
  return host ? hipMemcpy(*d, host, bytes, hipMemcpyHostToDevice) : hipMemset(*d, 0, bytes);
}

}  // namespace
}  // namespace qwen4

using qwen4::KvCheckArgs;

// bits[i] = f16 bits of x[i] (i < n <= 65536) as the prep stage rounds them; wide[i] = f32 bits of f16 `i` as the
// attend stage widens it (all 65536 codes). Returns 0, or the first HIP error.
extern "C" int qwen4_kv_f16_convert_check(const float *x, uint32_t n, uint16_t *bits, uint32_t *wide) {
  using namespace qwen4;
  if (n > 65536u) return int(hipErrorInvalidValue);
  void *dx = nullptr, *db = nullptr, *dw = nullptr;
  // One spare element, so that n = 0 still gets a buffer; only the n values of `x` are copied.
  hipError_t e = buffer(&dx, size_t(n) * 4 + 4, nullptr);
  if (e == hipSuccess && n > 0) e = hipMemcpy(dx, x, size_t(n) * 4, hipMemcpyHostToDevice);
  if (e == hipSuccess) e = buffer(&db, size_t(n) * 2 + 2, nullptr);
  if (e == hipSuccess) e = buffer(&dw, 65536u * 4, nullptr);
  if (e == hipSuccess) {
    KvCheckArgs a{};
    a.op = kOpConvert;
    a.n = n;
    a.x = static_cast<const float *>(dx);
    a.bits = static_cast<uint16_t *>(db);
    a.wide = static_cast<uint32_t *>(dw);
    e = launch(a, 64);
  }
  if (e == hipSuccess && n > 0) e = hipMemcpy(bits, db, size_t(n) * 2, hipMemcpyDeviceToHost);
  if (e == hipSuccess) e = hipMemcpy(wide, dw, 65536u * 4, hipMemcpyDeviceToHost);
  for (void *p : {dx, db, dw})
    if (p) {
      const hipError_t f = hipFree(p);
      if (e == hipSuccess) e = f;
    }
  return int(e);
}

// op_attn_prep of `t` tokens at positions p0..p0+t of one layer, with K and V from `k_raw` and `v_raw`
// ([t, 2 * 256] each), K norm weights `k_gamma` ([256]) and `inv_freq` ([32]); the other prep inputs are zero. Runs
// twice on `grid` workgroups: into f32 cells (`cells32`, [p0 + t, 1024] f32) and into f16 cells (`cells16`,
// [p0 + t, 1024] f16 bits). Cells before p0 are zero. Returns 0, or the first HIP error.
extern "C" int qwen4_kv_f16_prep_check(uint32_t t, uint32_t p0, const float *k_raw, const float *v_raw,
                                       const float *k_gamma, const float *inv_freq, float *cells32,
                                       uint16_t *cells16, uint32_t grid) {
  using namespace qwen4;
  constexpr uint32_t kCell = 2 * model::kKvHeads * model::kHeadDim;
  const size_t kv_in = size_t(t) * model::kKvHeads * model::kHeadDim * 4;
  const size_t cells = size_t(p0 + t) * kCell;
  void *p[14] = {};
  hipError_t e = buffer(&p[0], size_t(t) * model::kHeads * 2 * model::kHeadDim * 4, nullptr);  // q_raw
  if (e == hipSuccess) e = buffer(&p[1], kv_in, k_raw);
  if (e == hipSuccess) e = buffer(&p[2], kv_in, v_raw);
  if (e == hipSuccess) e = buffer(&p[3], size_t(t) * model::kIdxHeads * model::kIdxDim * 4, nullptr);  // iq_raw
  if (e == hipSuccess) e = buffer(&p[4], size_t(t) * model::kIdxDim * 4, nullptr);  // ik_raw
  if (e == hipSuccess) e = buffer(&p[5], model::kHeadDim * 4, nullptr);  // q_gamma
  if (e == hipSuccess) e = buffer(&p[6], model::kHeadDim * 4, k_gamma);
  if (e == hipSuccess) e = buffer(&p[7], model::kIdxDim * 4, nullptr);  // idxq_gamma
  if (e == hipSuccess) e = buffer(&p[8], model::kRopeDims / 2 * 4, inv_freq);
  if (e == hipSuccess) e = buffer(&p[9], size_t(t) * model::kHeads * model::kHeadDim * 4, nullptr);  // q_out
  if (e == hipSuccess) e = buffer(&p[10], size_t(t) * model::kHeads * model::kHeadDim * 4, nullptr);  // gate_out
  if (e == hipSuccess) e = buffer(&p[11], size_t(t) * model::kIdxHeads * model::kIdxDim * 4, nullptr);  // iq_out
  if (e == hipSuccess) e = buffer(&p[12], cells * 4, nullptr);  // kv_cache, f32 run then f16 run
  if (e == hipSuccess) e = buffer(&p[13], size_t(p0 + t) * model::kIdxDim * 4, nullptr);  // ik_cache
  for (uint32_t f16 = 0; f16 < 2 && e == hipSuccess; ++f16) {
    KvCheckArgs a{};
    a.op = kOpPrep;
    a.prep.q_raw = static_cast<const float *>(p[0]);
    a.prep.k_raw = static_cast<const float *>(p[1]);
    a.prep.v_raw = static_cast<const float *>(p[2]);
    a.prep.iq_raw = static_cast<const float *>(p[3]);
    a.prep.ik_raw = static_cast<const float *>(p[4]);
    a.prep.q_gamma = static_cast<const float *>(p[5]);
    a.prep.k_gamma = static_cast<const float *>(p[6]);
    a.prep.idxq_gamma = static_cast<const float *>(p[7]);
    a.prep.inv_freq = static_cast<const float *>(p[8]);
    a.prep.t = t;
    a.prep.p0 = p0;
    a.prep.q_out = static_cast<float *>(p[9]);
    a.prep.gate_out = static_cast<float *>(p[10]);
    a.prep.iq_out = static_cast<float *>(p[11]);
    a.prep.kv_cache = static_cast<float *>(p[12]);
    a.prep.ik_cache = static_cast<float *>(p[13]);
    a.prep.mrope_pos = nullptr;
    a.prep.kv_f16 = f16;
    e = hipMemset(p[12], 0, cells * 4);
    if (e == hipSuccess) e = launch(a, grid);
    if (e == hipSuccess)
      e = f16 ? hipMemcpy(cells16, p[12], cells * 2, hipMemcpyDeviceToHost)
              : hipMemcpy(cells32, p[12], cells * 4, hipMemcpyDeviceToHost);
  }
  for (void *q : p)
    if (q) {
      const hipError_t f = hipFree(q);
      if (e == hipSuccess) e = f;
    }
  return int(e);
}

// op_attn_attend of `t` tokens over `cells` cells ([cells, 1024]) of one layer: token i attends to cells
// sel[i * max_sel ..][.. sel_count[i]], with queries `q` and gates `gate` ([t, 16 * 256]). Runs twice on `grid`
// workgroups: on the f32 cells `cells32` into `out32`, and on the f16 cells `cells16` (bits) into `out16`
// ([t, 16 * 256] each). Returns 0, or the first HIP error.
extern "C" int qwen4_kv_f16_attend_check(uint32_t t, uint32_t cells, const float *cells32, const uint16_t *cells16,
                                         const float *q, const float *gate, const int32_t *sel,
                                         const uint32_t *sel_count, uint32_t max_sel, float *out32, float *out16,
                                         uint32_t grid) {
  using namespace qwen4;
  constexpr uint32_t kCell = 2 * model::kKvHeads * model::kHeadDim;
  const size_t rows = size_t(t) * model::kHeads * model::kHeadDim * 4;
  void *p[7] = {};
  hipError_t e = buffer(&p[0], size_t(cells) * kCell * 4, cells32);
  if (e == hipSuccess) e = buffer(&p[1], size_t(cells) * kCell * 2, cells16);
  if (e == hipSuccess) e = buffer(&p[2], rows, q);
  if (e == hipSuccess) e = buffer(&p[3], rows, gate);
  if (e == hipSuccess) e = buffer(&p[4], size_t(t) * max_sel * 4, sel);
  if (e == hipSuccess) e = buffer(&p[5], size_t(t) * 4, sel_count);
  if (e == hipSuccess) e = buffer(&p[6], rows, nullptr);
  for (uint32_t f16 = 0; f16 < 2 && e == hipSuccess; ++f16) {
    KvCheckArgs a{};
    a.op = kOpAttend;
    a.attend.q_out = static_cast<const float *>(p[2]);
    a.attend.gate_out = static_cast<const float *>(p[3]);
    a.attend.kv_cache = static_cast<const float *>(f16 ? p[1] : p[0]);
    a.attend.sel = static_cast<const int32_t *>(p[4]);
    a.attend.sel_count = static_cast<const uint32_t *>(p[5]);
    a.attend.t = t;
    a.attend.max_sel = max_sel;
    a.attend.attn_out = static_cast<float *>(p[6]);
    a.attend.kv_f16 = f16;
    e = hipMemset(p[6], 0xff, rows);
    if (e == hipSuccess) e = launch(a, grid);
    if (e == hipSuccess) e = hipMemcpy(f16 ? out16 : out32, p[6], rows, hipMemcpyDeviceToHost);
  }
  for (void *r : p)
    if (r) {
      const hipError_t f = hipFree(r);
      if (e == hipSuccess) e = f;
    }
  return int(e);
}
