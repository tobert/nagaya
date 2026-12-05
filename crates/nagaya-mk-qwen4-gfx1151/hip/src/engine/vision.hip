// SPDX-License-Identifier: MIT
// Standalone HIP kernels for Qwen4-35B-A3B 27-layer ViT (`model.visual.*`).
// Compiled as a separate object (`engine.vision.hip.o`) so `engine.mega.hip.o` register/LDS footprints are untouched.
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>

#include "common.h"
#include "rt.h"

namespace qwen4 {
namespace {

using v16s = short __attribute__((ext_vector_type(16)));
using v8f = float __attribute__((ext_vector_type(8)));

__device__ __attribute__((always_inline)) inline float bf16_to_f32(uint16_t b) {
  return __uint_as_float(uint32_t(b) << 16);
}

__device__ __attribute__((always_inline)) inline short vis_f32_to_bf16_rne(float f) {
  uint32_t u = __float_as_uint(f);
  if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<short>((u >> 16) | 0x0040u);
  const uint32_t rounding = 0x7fffu + ((u >> 16) & 1u);
  return static_cast<short>((u + rounding) >> 16);
}

__device__ __attribute__((always_inline)) inline float vis_apply_act(float v, uint32_t act_mode) {
  if (act_mode == 1u) {
    // gelu_pytorch_tanh: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    const float inner = kSqrt2OverPi * (v + 0.044715f * v * v * v);
    return 0.5f * v * (1.0f + tanhf(inner));
  }
  if (act_mode == 2u) {
    // Exact erf GELU (`nn.GELU()` in Qwen4MoeVisionPatchMerger)
    constexpr float kInvSqrt2 = 0.7071067811865475f;
    return 0.5f * v * (1.0f + erff(v * kInvSqrt2));
  }
  return v;
}

// Fast BF16 WMMA GEMM: Y[M, N] = act(X[M, K] @ W[N, K]^T + bias[N]) (act_mode == 3 adds into Y).
// Block = 256 threads (8 waves: 2 M-tiles x 4 N-tiles -> 32 x 64 output tile). Requires N % 16 == 0, K % 16 == 0.
__global__ __launch_bounds__(256) void k_vis_gemm_bf16_wmma(const uint16_t *w, const uint16_t *bias, const float *x,
                                                            float *y, uint32_t m, uint32_t n, uint32_t k,
                                                            uint32_t act_mode) {
  __shared__ alignas(32) short As[32][16];
  __shared__ alignas(32) short Bs[64][16];

  const uint32_t tid = threadIdx.x;
  const uint32_t wave = tid / 32u;
  const uint32_t lane = tid % 32u;
  const uint32_t r = lane % 16u;
  const uint32_t h = lane / 16u;
  const uint32_t wm = wave / 4u;  // 0..1
  const uint32_t wn = wave % 4u;  // 0..3

  const uint32_t m0 = blockIdx.y * 32u;
  const uint32_t n0 = blockIdx.x * 64u;

  v8f acc = {};
  for (uint32_t k0 = 0; k0 < k; k0 += 16u) {
    // Load As[32][16] (512 elems -> 2 per thread)
#pragma unroll
    for (uint32_t s = 0; s < 2u; ++s) {
      const uint32_t idx = tid + s * 256u;
      const uint32_t row = idx / 16u;
      const uint32_t col = idx % 16u;
      const uint32_t gm = m0 + row;
      As[row][col] = (gm < m) ? vis_f32_to_bf16_rne(x[uint64_t(gm) * k + (k0 + col)]) : short(0);
    }
    // Load Bs[64][16] (1024 elems -> 4 per thread)
#pragma unroll
    for (uint32_t s = 0; s < 4u; ++s) {
      const uint32_t idx = tid + s * 256u;
      const uint32_t row = idx / 16u;
      const uint32_t col = idx % 16u;
      const uint32_t gn = n0 + row;
      Bs[row][col] = (gn < n) ? static_cast<short>(w[uint64_t(gn) * k + (k0 + col)]) : short(0);
    }
    __syncthreads();

    const v16s a_vec = *reinterpret_cast<const v16s *>(&As[wm * 16u + r][0]);
    const v16s b_vec = *reinterpret_cast<const v16s *>(&Bs[wn * 16u + r][0]);
    acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a_vec, b_vec, acc);
    __syncthreads();
  }

  const uint32_t gn = n0 + wn * 16u + r;
  if (gn < n) {
    const float bval = bias ? bf16_to_f32(bias[gn]) : 0.0f;
#pragma unroll
    for (uint32_t i = 0; i < 8u; ++i) {
      const uint32_t gm = m0 + wm * 16u + 2u * i + h;
      if (gm < m) {
        const float v = acc[i] + bval;
        float *dst = y + uint64_t(gm) * n + gn;
        if (act_mode == 3u) *dst += v;
        else *dst = vis_apply_act(v, act_mode);
      }
    }
  }
}

// Exact F32-accumulated BF16 GEMM (for QWEN4_FAST_MM=0). Block = 16x16 threads.
__global__ __launch_bounds__(256) void k_vis_gemm_bf16_exact(const uint16_t *w, const uint16_t *bias, const float *x,
                                                             float *y, uint32_t m, uint32_t n, uint32_t k,
                                                             uint32_t act_mode) {
  __shared__ float As[16][16];
  __shared__ float Bs[16][16];
  const uint32_t ty = threadIdx.y, tx = threadIdx.x;
  const uint32_t gm = blockIdx.y * 16u + ty;
  const uint32_t gn = blockIdx.x * 16u + tx;
  float acc = 0.0f;
  for (uint32_t k0 = 0; k0 < k; k0 += 16u) {
    As[ty][tx] = (gm < m && k0 + tx < k) ? x[uint64_t(gm) * k + (k0 + tx)] : 0.0f;
    // Load B tile: row = blockIdx.x*16 + ty, col = k0 + tx -> store transposed Bs[tx][ty]
    const uint32_t b_row = blockIdx.x * 16u + ty;
    Bs[ty][tx] = (b_row < n && k0 + tx < k) ? bf16_to_f32(w[uint64_t(b_row) * k + (k0 + tx)]) : 0.0f;
    __syncthreads();
#pragma unroll
    for (uint32_t j = 0; j < 16u; ++j) acc = fmaf(As[ty][j], Bs[tx][j], acc);
    __syncthreads();
  }
  if (gm < m && gn < n) {
    const float v = acc + (bias ? bf16_to_f32(bias[gn]) : 0.0f);
    float *dst = y + uint64_t(gm) * n + gn;
    if (act_mode == 3u) *dst += v;
    else *dst = vis_apply_act(v, act_mode);
  }
}

// Add bilinear-interpolated (align_corners=True, side=48, merge=2) pos_embed[2304, 1152] into h[P, 1152].
__global__ __launch_bounds__(256) void k_vis_pos_embed_add(float *h, const uint16_t *pos_embed, uint32_t grid_h,
                                                           uint32_t grid_w) {
  constexpr uint32_t kDim = 1152u;
  constexpr uint32_t kSide = 48u;
  const uint32_t p = blockIdx.x;
  const uint32_t blocks_w = grid_w / 2u;
  const uint32_t tok = p / 4u;
  const uint32_t inner = p % 4u;
  const uint32_t row = (tok / blocks_w) * 2u + (inner / 2u);
  const uint32_t col = (tok % blocks_w) * 2u + (inner % 2u);

  const float h_denom = float(grid_h > 1u ? grid_h - 1u : 1u);
  const float w_denom = float(grid_w > 1u ? grid_w - 1u : 1u);
  const float src_h = float(row) * float(kSide - 1u) / h_denom;
  const float src_w = float(col) * float(kSide - 1u) / w_denom;
  const float fh = floorf(src_h);
  const float fw = floorf(src_w);
  const uint32_t h0 = uint32_t(fh);
  const uint32_t w0 = uint32_t(fw);
  const uint32_t h1 = (h0 + 1u < kSide) ? (h0 + 1u) : (kSide - 1u);
  const uint32_t w1 = (w0 + 1u < kSide) ? (w0 + 1u) : (kSide - 1u);
  const float dh = src_h - fh;
  const float dw = src_w - fw;
  const float wh0 = 1.0f - dh, wh1 = dh;
  const float ww0 = 1.0f - dw, ww1 = dw;

  const uint16_t *r00 = pos_embed + uint64_t(h0 * kSide + w0) * kDim;
  const uint16_t *r01 = pos_embed + uint64_t(h0 * kSide + w1) * kDim;
  const uint16_t *r10 = pos_embed + uint64_t(h1 * kSide + w0) * kDim;
  const uint16_t *r11 = pos_embed + uint64_t(h1 * kSide + w1) * kDim;
  float *out = h + uint64_t(p) * kDim;

  for (uint32_t d = threadIdx.x; d < kDim; d += blockDim.x) {
    const float pe = (wh0 * ww0) * bf16_to_f32(r00[d]) + (wh0 * ww1) * bf16_to_f32(r01[d]) +
                     (wh1 * ww0) * bf16_to_f32(r10[d]) + (wh1 * ww1) * bf16_to_f32(r11[d]);
    out[d] += pe;
  }
}

// LayerNorm (eps = 1e-6) over rows of width `dim` (1152), BF16 weight & bias, f64 mean/var reduction.
__global__ __launch_bounds__(256) void k_vis_layernorm(const float *x, float *y, const uint16_t *w, const uint16_t *b,
                                                       uint32_t dim) {
  __shared__ double smem[8];
  const uint32_t row = blockIdx.x;
  const uint32_t tid = threadIdx.x;
  const uint32_t wave = tid / 32u;
  const uint32_t lane = tid % 32u;
  const float *xr = x + uint64_t(row) * dim;
  float *yr = y + uint64_t(row) * dim;

  double sum = 0.0;
  for (uint32_t d = tid; d < dim; d += 256u) sum += double(xr[d]);
  for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor(sum, off, 32);
  if (lane == 0) smem[wave] = sum;
  __syncthreads();
  double mean = 0.0;
  for (uint32_t i = 0; i < 8u; ++i) mean += smem[i];
  mean /= double(dim);
  __syncthreads();

  double var = 0.0;
  for (uint32_t d = tid; d < dim; d += 256u) {
    const double diff = double(xr[d]) - mean;
    var += diff * diff;
  }
  for (int off = 16; off > 0; off >>= 1) var += __shfl_xor(var, off, 32);
  if (lane == 0) smem[wave] = var;
  __syncthreads();
  double vtot = 0.0;
  for (uint32_t i = 0; i < 8u; ++i) vtot += smem[i];
  const double inv = 1.0 / sqrt(vtot / double(dim) + 1e-6);

  for (uint32_t d = tid; d < dim; d += 256u) {
    const float normed = float((double(xr[d]) - mean) * inv);
    yr[d] = normed * bf16_to_f32(w[d]) + bf16_to_f32(b[d]);
  }
}

// 2D axial vision RoPE in-place on Q and K inside qkv[P, 3, 16, 72] (head_dim=72, theta=10000).
__global__ __launch_bounds__(256) void k_vis_rope_qkv(float *qkv, uint32_t grid_h, uint32_t grid_w) {
  constexpr uint32_t kHeads = 16u;
  constexpr uint32_t kHd = 72u;
  constexpr uint32_t kHalf = 36u;
  const uint32_t p = blockIdx.x;
  const uint32_t blocks_w = grid_w / 2u;
  const uint32_t tok = p / 4u;
  const uint32_t inner = p % 4u;
  const float row = float((tok / blocks_w) * 2u + (inner / 2u));
  const float col = float((tok % blocks_w) * 2u + (inner % 2u));

  // Total (qk=2, head=16, j=36) = 1152 pairs per patch.
  for (uint32_t idx = threadIdx.x; idx < 2u * kHeads * kHalf; idx += 256u) {
    const uint32_t j = idx % kHalf;
    const uint32_t h = (idx / kHalf) % kHeads;
    const uint32_t qk = idx / (kHalf * kHeads);  // 0=Q, 1=K
    const uint32_t k = j % 18u;
    const float inv_freq = 1.0f / powf(10000.0f, float(2u * k) / 36.0f);
    const float freq = (j < 18u ? row : col) * inv_freq;
    const float c = cosf(freq), s = sinf(freq);
    float *base = qkv + (uint64_t(p) * 3u + qk) * (kHeads * kHd) + h * kHd;
    const float x0 = base[j];
    const float x1 = base[j + kHalf];
    base[j] = x0 * c - x1 * s;
    base[j + kHalf] = x1 * c + x0 * s;
  }
}

// Bidirectional multi-head self-attention for ViT (16 heads, head_dim=72, online softmax, LDS K/V tiling).
// Grid: (ceil(P / 8), 16), Block: 256 (8 waves = 8 query patches per WG).
__global__ __launch_bounds__(256) void k_vis_attn(const float *qkv, float *out, uint32_t p) {
  constexpr uint32_t kHeads = 16u;
  constexpr uint32_t kHd = 72u;
  constexpr uint32_t kStride = 3u * kHeads * kHd;  // 3456
  constexpr uint32_t kTile = 32u;
  constexpr float kScale = 0.11785113019775793f;  // 1 / sqrt(72)

  __shared__ float Ks[kTile][kHd];
  __shared__ float Vs[kTile][kHd];

  const uint32_t tid = threadIdx.x;
  const uint32_t wave = tid / 32u;
  const uint32_t lane = tid % 32u;
  const uint32_t head = blockIdx.y;
  const uint32_t q_pos = blockIdx.x * 8u + wave;

  float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f;
  if (q_pos < p) {
    const float *qp = qkv + uint64_t(q_pos) * kStride + head * kHd;
    q0 = qp[lane];
    q1 = qp[lane + 32u];
    if (lane < 8u) q2 = qp[lane + 64u];
  }
  float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f;
  float m = -1e30f;
  float l = 0.0f;

  for (uint32_t s0 = 0; s0 < p; s0 += kTile) {
    const uint32_t chunk = (p - s0 < kTile) ? (p - s0) : kTile;
    // Cooperatively load chunk x 72 floats for K and V.
    for (uint32_t idx = tid; idx < chunk * kHd; idx += 256u) {
      const uint32_t ds = idx / kHd;
      const uint32_t d = idx % kHd;
      const float *base = qkv + uint64_t(s0 + ds) * kStride + head * kHd;
      Ks[ds][d] = base[kHeads * kHd + d];
      Vs[ds][d] = base[2u * kHeads * kHd + d];
    }
    __syncthreads();

    if (q_pos < p) {
      for (uint32_t ds = 0; ds < chunk; ++ds) {
        float dot = fmaf(q0, Ks[ds][lane], fmaf(q1, Ks[ds][lane + 32u], 0.0f));
        if (lane < 8u) dot = fmaf(q2, Ks[ds][lane + 64u], dot);
        dot = wave_sum(dot) * kScale;
        const float nm = fmaxf(m, dot);
        const float alpha = expf(m - nm);
        const float beta = expf(dot - nm);
        o0 = fmaf(o0, alpha, beta * Vs[ds][lane]);
        o1 = fmaf(o1, alpha, beta * Vs[ds][lane + 32u]);
        if (lane < 8u) o2 = fmaf(o2, alpha, beta * Vs[ds][lane + 64u]);
        l = l * alpha + beta;
        m = nm;
      }
    }
    __syncthreads();
  }

  if (q_pos < p) {
    const float inv_l = 1.0f / l;
    float *op = out + uint64_t(q_pos) * (kHeads * kHd) + head * kHd;
    op[lane] = o0 * inv_l;
    op[lane + 32u] = o1 * inv_l;
    if (lane < 8u) op[lane + 64u] = o2 * inv_l;
  }
}

}  // namespace
}  // namespace qwen4

extern "C" {

void qwen4_vis_gemm_bf16(const uint16_t *w, const uint16_t *bias, const float *x, float *y, uint32_t m, uint32_t n,
                         uint32_t k, uint32_t act_mode, uint32_t fast) {
  if (fast) {
    dim3 grid((n + 63u) / 64u, (m + 31u) / 32u);
    hipLaunchKernelGGL(qwen4::k_vis_gemm_bf16_wmma, grid, dim3(256), 0, nullptr, w, bias, x, y, m, n, k, act_mode);
  } else {
    dim3 grid((n + 15u) / 16u, (m + 15u) / 16u);
    hipLaunchKernelGGL(qwen4::k_vis_gemm_bf16_exact, grid, dim3(16, 16), 0, nullptr, w, bias, x, y, m, n, k, act_mode);
  }
  QWEN4_HIP_CHECK(hipGetLastError());
}

void qwen4_vis_pos_embed_add(float *h, const uint16_t *pos_embed, uint32_t grid_h, uint32_t grid_w) {
  const uint32_t p = grid_h * grid_w;
  hipLaunchKernelGGL(qwen4::k_vis_pos_embed_add, dim3(p), dim3(256), 0, nullptr, h, pos_embed, grid_h, grid_w);
  QWEN4_HIP_CHECK(hipGetLastError());
}

void qwen4_vis_layernorm(const float *x, float *y, const uint16_t *w, const uint16_t *b, uint32_t rows, uint32_t dim) {
  hipLaunchKernelGGL(qwen4::k_vis_layernorm, dim3(rows), dim3(256), 0, nullptr, x, y, w, b, dim);
  QWEN4_HIP_CHECK(hipGetLastError());
}

void qwen4_vis_rope_qkv(float *qkv, uint32_t grid_h, uint32_t grid_w) {
  const uint32_t p = grid_h * grid_w;
  hipLaunchKernelGGL(qwen4::k_vis_rope_qkv, dim3(p), dim3(256), 0, nullptr, qkv, grid_h, grid_w);
  QWEN4_HIP_CHECK(hipGetLastError());
}

void qwen4_vis_attn(const float *qkv, float *out, uint32_t p) {
  dim3 grid((p + 7u) / 8u, 16u);
  hipLaunchKernelGGL(qwen4::k_vis_attn, grid, dim3(256), 0, nullptr, qkv, out, p);
  QWEN4_HIP_CHECK(hipGetLastError());
}

void qwen4_vis_sync() { QWEN4_HIP_CHECK(hipDeviceSynchronize()); }

}  // extern "C"
