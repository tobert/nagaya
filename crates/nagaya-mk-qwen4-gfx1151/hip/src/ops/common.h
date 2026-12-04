// SPDX-License-Identifier: MIT
// Shared device primitives for Qwen4 ops: fixed reduction order, LDS arena, and thread_id() LICM guard.
#pragma once
#include <hip/hip_runtime.h>
#include <cstdint>

#include "trap.h"

namespace qwen4 {

constexpr uint32_t kBlockThreads = 256;  // 8 wave32s per workgroup
constexpr uint32_t kWave = 32;

// Workgroup barrier ordering LDS only (avoids global L0 invalidation and vmcnt wait when global data is
// already ordered by a grid barrier).
__device__ __attribute__((always_inline)) inline void lds_sync() {
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
  __builtin_amdgcn_s_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

// Empty asm prevents LLVM IR LICM from hoisting thread-derived address math across all stages of k_mega.
__device__ __attribute__((always_inline)) inline uint32_t thread_id() {
  uint32_t t = threadIdx.x;
  asm volatile("" : "+v"(t));
  return t;
}

// Shared kernel-wide LDS arena so static LDS is the max across ops rather than the sum.
// Total static LDS of k_mega is ~10.4 KiB (9216 B arena + ~1.2 KiB per-op scratch/barrier state),
// fitting 4 WGs/WGP (grid 80 on gfx1151) comfortably within the 64 KiB LDS budget.
constexpr uint32_t kLdsArenaBytes = 9216;
__device__ __attribute__((always_inline)) inline uint8_t *lds_arena() {
  __shared__ __attribute__((aligned(16))) uint8_t arena[kLdsArenaBytes];
  return arena;
}

// Deterministic wave-wide sum via fixed xor-butterfly.
__device__ inline float wave_sum(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, kWave);
  return v;
}

// Deterministic block-wide sum over kBlockThreads threads: wave sums, then 8 partials in wave order.
__device__ inline float block_sum(float v, float *scratch) {
  const uint32_t w = threadIdx.x / kWave, l = threadIdx.x % kWave;
  v = wave_sum(v);
  __syncthreads();
  if (l == 0) scratch[w] = v;
  __syncthreads();
  float t = 0.f;
#pragma unroll
  for (uint32_t i = 0; i < kBlockThreads / kWave; ++i) t += scratch[i];
  __syncthreads();
  return t;
}

}  // namespace qwen4
