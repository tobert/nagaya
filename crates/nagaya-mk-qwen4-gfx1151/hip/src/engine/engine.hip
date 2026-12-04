// SPDX-License-Identifier: MIT
// Unfused stage launcher (k_stage, its own TU so gfx1151 module-LDS lowering never mixes two LDS kernels).
#include "device.h"
#include "engine.h"
#include "stage_layout.h"

namespace qwen4 {

__global__ void __launch_bounds__(kBlockThreads) k_stage(const Stage *__restrict__ s, Control *ctl, uint32_t site) {
  __shared__ uint32_t stop;
  if (thread_id() == 0) {
    uint32_t v = 0;
    if (ld_acquire_sys(&ctl->abort) != 0) {
      set_status(ctl, kAborted, site);
      v = 1;
    } else if (ld_acquire_sys(&ctl->status) != 0) {
      v = 1;
    }
    stop = v;
  }
  __syncthreads();
  if (stop) return;
  run_stage(*s, blockIdx.x, gridDim.x);
}

const void *stage_kernel() { return reinterpret_cast<const void *>(&k_stage); }

constexpr uint32_t kUnfusedGrid = 1024;

Engine::Engine(double watchdog_deadline_s)
    : wd_(cb_, WatchdogConfig{.deadline_s = watchdog_deadline_s}, /*armed=*/false) {
  trap_sink_install();
}

Engine::~Engine() {
  if (launched_ev_) (void)hipEventDestroy(launched_ev_);
}

void Engine::make_event() {
  if (!launched_ev_) {
    QWEN4_HIP_CHECK(hipEventCreate(&launched_ev_));
  }
}

LaunchResult Engine::result() {
  return LaunchResult{cb_.status(), cb_.host()->status_site, cb_.host()->status_wg, wd_.reason().empty() ? 0u : 1u};
}

LaunchResult Engine::launch_fused(const Stage *ds, uint32_t n, int grid, uint32_t skip) {
  cb_.begin_pass();
  Control *ctl = cb_.device();
  Barrier *bar = cb_.barrier();
  EventRingView ev{};
  void *args[] = {&ds, &n, &ctl, &bar, &skip, &ev};
  wd_.begin();
  make_event();
  launch_coop(mega_kernel(), grid, kBlockThreads, args, 0, 0);
  QWEN4_HIP_CHECK(hipEventRecord(launched_ev_, 0));
  wd_.arm(launched_ev_);
  QWEN4_HIP_CHECK(hipDeviceSynchronize());
  wd_.finish();
  cb_.end_pass();
  return result();
}

LaunchResult Engine::launch_each(const Stage *ds, uint32_t n) {
  cb_.begin_pass();
  Control *ctl = cb_.device();
  make_event();
  wd_.begin();
  for (uint32_t i = 0; i < n; ++i) {
    k_stage<<<kUnfusedGrid, kBlockThreads>>>(ds + i, ctl, i);
    QWEN4_HIP_CHECK(hipGetLastError());
    QWEN4_HIP_CHECK(hipEventRecord(launched_ev_, 0));
    if (i == 0) wd_.arm(launched_ev_);
  }
  QWEN4_HIP_CHECK(hipDeviceSynchronize());
  wd_.finish();
  cb_.end_pass();
  return result();
}

}  // namespace qwen4
