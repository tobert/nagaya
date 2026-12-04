// SPDX-License-Identifier: MIT
// Persistent megakernel (k_mega): its own TU so gfx1151 LDS lowering never mixes two LDS kernels.
#include "device.h"
#include "stage.h"

namespace qwen4 {

__global__ void __launch_bounds__(kBlockThreads) __attribute__((amdgpu_waves_per_eu(8)))
    k_mega(const Stage *__restrict__ stages, uint32_t n, Control *ctl, Barrier *bar, uint32_t skip_barrier,
           EventRingView ev) {
  const bool events = ev.records != nullptr;
  uint32_t tail_role = 0;
  for (uint32_t i = 0; i < n; ++i) {
    const uint64_t t_begin = events ? uint64_t(wall_clock64()) : 0;
    const uint32_t sched = stages[i].sched;
    const uint32_t rot = sched & kSchedRotMask;
    if (tail_role != 2)
      run_stage(stages[i], tail_role ? 0u : (rot ? (blockIdx.x + rot) % gridDim.x : blockIdx.x),
                tail_role ? 1u : gridDim.x);
    if (events) {
      __syncthreads();
      if (threadIdx.x == 0) {
        EventRecord r{};
        r.stage = uint16_t(i);
        r.layer = uint16_t(stages[i].layer);
        r.wg = blockIdx.x;
        r.t_begin = t_begin;
        r.t_end = uint64_t(wall_clock64());
        r.payload[0] = stages[i].op;
        r.payload[1] = __builtin_amdgcn_s_getreg((31 << 11) | 23);
        ring_push(ctl, ev, blockIdx.x, r, 0x80000000u | i);
      }
    }
    if (tail_role != 0) {
      const bool ok = grid_tail_release(ctl, bar, tail_role, i);
      tail_role = 0;
      if (!ok) return;
      continue;
    }
    if (i == skip_barrier) continue;
    if (sched & kSchedNoBarrier) {
      lds_sync();
      continue;
    }
    if (skip_barrier != UINT32_MAX && (skip_barrier & 0x80000000u) && i >= (skip_barrier & 0x7fffffffu) &&
        blockIdx.x == 0)
      return;
    if (i + 1 < n && (stages[i + 1].sched & kSchedTail)) {
      tail_role = grid_arrive_hold(ctl, bar, gridDim.x, i);
      if (tail_role == 0) return;
      continue;
    }
    if (!grid_barrier(ctl, bar, gridDim.x, i)) return;
  }
}

const void *mega_kernel() { return reinterpret_cast<const void *>(&k_mega); }

}  // namespace qwen4
