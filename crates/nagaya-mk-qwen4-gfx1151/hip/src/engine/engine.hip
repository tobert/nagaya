// SPDX-License-Identifier: MIT
// Unfused stage launcher (k_stage, its own TU so gfx1151 module-LDS lowering never mixes two LDS kernels).
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <tuple>
#include <vector>

#include "device.h"
#include "engine.h"
#include "stage_layout.h"

namespace qwen4 {

namespace {

const char *op_name(uint32_t op) {
  switch (op) {
    case kStMm: return "mm";
    case kStRms: return "rms";
    case kStSiluScale: return "silu_scale";
    case kStHcMix: return "hc_mix";
    case kStHcCombine: return "hc_combine";
    case kStEmbed: return "embed";
    case kStRepeat4: return "repeat4";
    case kStPleGate: return "ple_gate";
    case kStPleConv: return "ple_conv";
    case kStAdd: return "add";
    case kStGdnConv: return "gdn_conv";
    case kStGdnCore: return "gdn_core";
    case kStMoeRouter: return "moe_router";
    case kStMoeGroup: return "moe_group";
    case kStMoeGu: return "moe_gu";
    case kStMoeDown: return "moe_down";
    case kStSwiglu: return "swiglu";
    case kStMoeCombine: return "moe_combine";
    case kStAttnPrep: return "attn_prep";
    case kStAttnSelect: return "attn_select";
    case kStAttnCore: return "attn_core";
    case kStMmWmma: return "mm_wmma";
    case kStMmKsum: return "mm_ksum";
    case kStHcCombineRms: return "hc_comb_rms";
    case kStAttnScore: return "attn_score";
    case kStAttnEmit: return "attn_emit";
    case kStAttnPool: return "attn_pool";
    case kStBcastAdd: return "bcast_add";
    default: return "other";
  }
}

bool profile_enabled() {
  const char *v = std::getenv("QWEN4_PROFILE");
  return v != nullptr && v[0] == '1' && v[1] == '\0';
}

void print_profile(const Stage *ds, uint32_t n, int grid, const EventRingView &ev) {
  std::vector<Stage> h_st(n);
  if (hipMemcpy(h_st.data(), ds, size_t(n) * sizeof(Stage), hipMemcpyDeviceToHost) != hipSuccess) return;
  std::vector<uint64_t> s_min(n, UINT64_MAX), s_max(n, 0);
  std::vector<uint64_t> wg_min(n, UINT64_MAX), wg_max(n, 0);
  for (uint32_t w = 0; w < ev.lanes; ++w) {
    const uint64_t cnt = ev.headers[w].head;
    const uint64_t take = cnt < ev.capacity ? cnt : ev.capacity;
    for (uint64_t k = 0; k < take; ++k) {
      const EventRecord &r = ev.records[size_t(w) * ev.capacity + k];
      if (r.stage < n && r.t_end >= r.t_begin) {
        s_min[r.stage] = std::min(s_min[r.stage], r.t_begin);
        s_max[r.stage] = std::max(s_max[r.stage], r.t_end);
        const uint64_t dt = r.t_end - r.t_begin;
        wg_min[r.stage] = std::min(wg_min[r.stage], dt);
        wg_max[r.stage] = std::max(wg_max[r.stage], dt);
      }
    }
  }
  uint64_t t0 = UINT64_MAX, t1 = 0;
  for (uint32_t i = 0; i < n; ++i) {
    if (s_min[i] != UINT64_MAX) {
      t0 = std::min(t0, s_min[i]);
      t1 = std::max(t1, s_max[i]);
    }
  }
  if (t0 >= t1) return;
  const double tick_ms = 1000.0 / double(kWallHz);
  double total_ms = double(t1 - t0) * tick_ms;
  double bar_ms = 0.0;
  uint32_t bar_cnt = 0;
  struct Acc {
    double crit_ms = 0.0;
    double work_ms = 0.0;
    double avg_ms = 0.0;
    uint32_t count = 0;
  };
  std::map<uint32_t, Acc> by_op;
  // Key: (op, n, k, t, ksplit)
  std::map<std::tuple<uint32_t, uint32_t, uint32_t, uint32_t, uint32_t>, Acc> by_shape;
  std::vector<double> wg_sum(n, 0.0);
  std::vector<uint32_t> wg_cnt(n, 0);
  for (uint32_t w = 0; w < ev.lanes; ++w) {
    const uint64_t cnt = ev.headers[w].head;
    const uint64_t take = cnt < ev.capacity ? cnt : ev.capacity;
    for (uint64_t k = 0; k < take; ++k) {
      const EventRecord &r = ev.records[size_t(w) * ev.capacity + k];
      if (r.stage < n && r.t_end >= r.t_begin) {
        wg_sum[r.stage] += double(r.t_end - r.t_begin) * tick_ms;
        wg_cnt[r.stage] += 1;
      }
    }
  }
  uint64_t prev_end = t0;
  for (uint32_t i = 0; i < n; ++i) {
    if (s_min[i] == UINT64_MAX) continue;
    const double crit = s_max[i] > prev_end ? double(s_max[i] - prev_end) * tick_ms : 0.0;
    if (s_max[i] > prev_end) prev_end = s_max[i];
    const double work = double(wg_max[i]) * tick_ms;
    const double avg = wg_cnt[i] ? wg_sum[i] / double(wg_cnt[i]) : 0.0;
    auto &oa = by_op[h_st[i].op];
    oa.crit_ms += crit;
    oa.work_ms += work;
    oa.avg_ms += avg;
    oa.count += 1;
    uint32_t sn = 0, sk = 0, st = 0, sks = 0;
    if (h_st[i].op == kStMm || h_st[i].op == kStMmWmma || h_st[i].op == kStMmKsum) {
      sn = h_st[i].mm.n;
      sk = h_st[i].mm.k;
      st = h_st[i].mm.t;
      sks = h_st[i].mm.ksplit;
    }
    auto &sa = by_shape[{h_st[i].op, sn, sk, st, sks}];
    sa.crit_ms += crit;
    sa.work_ms += work;
    sa.avg_ms += avg;
    sa.count += 1;
    if (i + 1 < n && s_min[i + 1] != UINT64_MAX && s_min[i + 1] > s_max[i]) {
      bar_ms += double(s_min[i + 1] - s_max[i]) * tick_ms;
      bar_cnt += 1;
    }
  }
  std::fprintf(stderr, "\n[QWEN4_PROFILE] stages=%u grid=%d total=%.3f ms barriers=%u (%.3f ms)\n", n, grid, total_ms,
               bar_cnt, bar_ms);
  std::vector<std::pair<double, uint32_t>> ops;
  for (auto &[op, a] : by_op) ops.push_back({a.work_ms, op});
  std::sort(ops.begin(), ops.end(), [](auto &a, auto &b) { return a.first > b.first; });
  for (auto &[ms, op] : ops) {
    const auto &a = by_op[op];
    if (ms < 0.05) continue;
    std::fprintf(stderr, "  op %-12s cnt=%4u crit=%6.2f ms (%4.1f%%) max_wg=%6.2f ms avg_wg=%6.2f ms (util=%3.0f%%)\n",
                 op_name(op), a.count, a.crit_ms, 100.0 * a.crit_ms / total_ms, a.work_ms, a.avg_ms,
                 a.work_ms > 0.0 ? 100.0 * a.avg_ms / a.work_ms : 100.0);
  }
  using SKey = std::tuple<uint32_t, uint32_t, uint32_t, uint32_t, uint32_t>;
  std::vector<std::pair<double, SKey>> shapes;
  for (auto &[k, a] : by_shape) shapes.push_back({a.work_ms, k});
  std::sort(shapes.begin(), shapes.end(), [](auto &a, auto &b) { return a.first > b.first; });
  std::fprintf(stderr, "  top shapes (sorted by max_wg):\n");
  for (size_t idx = 0; idx < shapes.size() && idx < 18; ++idx) {
    const auto &[ms, k] = shapes[idx];
    const auto &a = by_shape[k];
    std::fprintf(
        stderr,
        "    %-12s n=%6u k=%4u t=%3u ks=%2u cnt=%3u crit=%6.2f ms (%4.1f%%) max_wg=%6.2f ms avg_wg=%6.2f ms (util=%3.0f%%)\n",
        op_name(std::get<0>(k)), std::get<1>(k), std::get<2>(k), std::get<3>(k), std::get<4>(k), a.count, a.crit_ms,
        100.0 * a.crit_ms / total_ms, a.work_ms, a.avg_ms, a.work_ms > 0.0 ? 100.0 * a.avg_ms / a.work_ms : 100.0);
  }
}

}  // namespace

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
  const bool prof = profile_enabled() && n > 0 && grid > 0;
  if (prof) {
    uint32_t cap = 1;
    while (cap < n + 16) cap <<= 1;
    ev.lanes = uint32_t(grid);
    ev.capacity = cap;
    QWEN4_HIP_CHECK(hipHostMalloc(reinterpret_cast<void **>(&ev.records), size_t(grid) * cap * sizeof(EventRecord)));
    QWEN4_HIP_CHECK(hipHostMalloc(reinterpret_cast<void **>(&ev.headers), size_t(grid) * sizeof(RingLaneHeader)));
    std::memset(ev.headers, 0, size_t(grid) * sizeof(RingLaneHeader));
  }
  void *args[] = {&ds, &n, &ctl, &bar, &skip, &ev};
  wd_.begin();
  make_event();
  launch_coop(mega_kernel(), grid, kBlockThreads, args, 0, 0);
  QWEN4_HIP_CHECK(hipEventRecord(launched_ev_, 0));
  wd_.arm(launched_ev_);
  QWEN4_HIP_CHECK(hipDeviceSynchronize());
  wd_.finish();
  cb_.end_pass();
  if (prof) {
    print_profile(ds, n, grid, ev);
    (void)hipHostFree(ev.records);
    (void)hipHostFree(ev.headers);
  }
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
