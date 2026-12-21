// SPDX-License-Identifier: MIT
// Device side of the runtime rails: bounded spins, grid barrier (with tail support), event ring push.
#pragma once
#include "rt.h"

namespace qwen4 {

__device__ inline uint32_t ld_acquire_sys(const uint32_t *p) {
  return __hip_atomic_load(p, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
}
__device__ inline uint32_t ld_acquire_agent(const uint32_t *p) {
  return __hip_atomic_load(p, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
}
__device__ inline uint32_t ld_relaxed_sys(const uint32_t *p) {
  return __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}
__device__ inline uint32_t ld_relaxed_agent(const uint32_t *p) {
  return __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}

__device__ inline void set_status(Control *c, uint32_t status, uint32_t site) {
  uint32_t expected = 0;
  if (__hip_atomic_compare_exchange_strong(&c->status, &expected, status, __ATOMIC_ACQ_REL,
                                           __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM)) {
    __hip_atomic_store(&c->status_wg, blockIdx.x, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    __hip_atomic_store(&c->status_site, site, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
  }
}

template <class Pred>
__device__ inline bool spin_until(Control *c, Pred pred, uint32_t site,
                                  uint64_t ticks = kDefaultSpinTicks) {
  if (ticks > kMaxSpinTicks) ticks = kMaxSpinTicks;
  const uint64_t t0 = wall_clock64();
  for (uint32_t i = 0;; ++i) {
    if (pred()) return true;
    if ((i & 63) == 0) {
      if (ld_relaxed_sys(&c->abort) != 0) {
        set_status(c, kAborted, site);
        return false;
      }
      if (ld_relaxed_sys(&c->status) != 0) return false;
      if (uint64_t(wall_clock64()) - t0 > ticks) {
        set_status(c, kSpinTimeout, site);
        return false;
      }
    }
    __builtin_amdgcn_s_sleep(32);
  }
}

__device__ inline bool grid_barrier(Control *c, Barrier *b, uint32_t nblocks, uint32_t site) {
  __shared__ uint32_t ok_shared;
  uint32_t stop_seen = 0;
  if (threadIdx.x == 0) stop_seen = ld_relaxed_sys(&c->abort) | (ld_relaxed_sys(&c->status) << 1);
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
  __syncthreads();
  if (threadIdx.x == 0) {
    const uint32_t gen = ld_acquire_agent(&b->generation);
    const uint32_t arrived =
        __hip_atomic_fetch_add(&b->count, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) + 1;
    bool ok = true;
    if (arrived == nblocks) {
      if (stop_seen != 0) {
        if ((stop_seen & 1) != 0) set_status(c, kAborted, site);
        ok = false;
      } else {
        __hip_atomic_store(&b->count, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        __hip_atomic_store(&b->generation, gen + 1, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
      }
    } else {
      ok = spin_until(c, [&] { return ld_relaxed_agent(&b->generation) != gen; }, site);
    }
    ok_shared = ok;
  }
  __syncthreads();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
  return ok_shared != 0;
}

__device__ __attribute__((always_inline)) inline uint32_t &tail_gen_slot() {
  __shared__ uint32_t gen;
  return gen;
}

__device__ __attribute__((always_inline)) inline uint32_t grid_arrive_hold(Control *c, Barrier *b, uint32_t nblocks,
                                                                            uint32_t site) {
  __shared__ uint32_t role_shared;
  uint32_t stop_seen = 0;
  if (threadIdx.x == 0) stop_seen = ld_relaxed_sys(&c->abort) | (ld_relaxed_sys(&c->status) << 1);
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
  __syncthreads();
  if (threadIdx.x == 0) {
    const uint32_t gen = ld_acquire_agent(&b->generation);
    const uint32_t arrived =
        __hip_atomic_fetch_add(&b->count, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) + 1;
    uint32_t role = 2;
    if (arrived == nblocks) {
      if (stop_seen != 0) {
        if ((stop_seen & 1) != 0) set_status(c, kAborted, site);
        role = 0;
      } else {
        role = 1;
      }
    }
    tail_gen_slot() = gen;
    role_shared = role;
  }
  __syncthreads();
  const uint32_t role = __builtin_amdgcn_readfirstlane(role_shared);
  if (role == 1) __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
  return role;
}

__device__ __attribute__((always_inline)) inline bool grid_tail_release(Control *c, Barrier *b, uint32_t role,
                                                                        uint32_t site) {
  __shared__ uint32_t ok_shared;
  if (role == 1) {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    __syncthreads();
    if (threadIdx.x == 0) {
      const uint32_t gen = tail_gen_slot();
      __hip_atomic_store(&b->count, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
      __hip_atomic_store(&b->generation, gen + 1, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    }
    return true;
  }
  if (role != 2) return false;
  if (threadIdx.x == 0) {
    const uint32_t gen = tail_gen_slot();
    ok_shared = spin_until(c, [&] { return ld_relaxed_agent(&b->generation) != gen; }, site);
  }
  __syncthreads();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
  return ok_shared != 0;
}

__device__ inline bool ring_push(Control *c, const EventRingView &r, uint32_t lane,
                                 EventRecord rec, uint32_t site) {
  RingLaneHeader *h = &r.headers[lane];
  const uint64_t head = __hip_atomic_load(&h->head, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
  if (head - __hip_atomic_load(&h->tail, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) >= r.capacity) {
    const bool ok = spin_until(
        c,
        [&] {
          return head - __hip_atomic_load(&h->tail, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM) < r.capacity;
        },
        site);
    if (!ok) return false;
  }
  rec.seq = uint32_t(head);
  EventRecord *dst = &r.records[size_t(lane) * r.capacity + (head & (r.capacity - 1))];
  dst->seq = rec.seq;
  dst->pass = rec.pass;
  dst->stage = rec.stage;
  dst->layer = rec.layer;
  dst->wg = rec.wg;
  dst->t_begin = rec.t_begin;
  dst->t_end = rec.t_end;
#pragma unroll
  for (int i = 0; i < 8; ++i) dst->payload[i] = rec.payload[i];
  __hip_atomic_store(&h->head, head + 1, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
  return true;
}

}  // namespace qwen4
