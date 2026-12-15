// SPDX-License-Identifier: MIT
// Engine runtime layer: launches of pass stages under ControlBlock and Watchdog, GDN bf16 rounding,
// and device control-vector application.
#pragma once
#include <hip/hip_runtime.h>

#include <cstdint>
#include <string>

#include "model.h"
#include "rt.h"
#include "stage.h"

namespace qwen4 {

struct Context {
  uint32_t n = 0;
  uint32_t max = 0;
  float *gdn_state = nullptr;   // [30][32][128][128]
  float *gdn_conv = nullptr;    // [30][3][8192]
  float *ple_conv = nullptr;    // [9][8192]
  float *kv = nullptr;          // [10][max][2][2][256]
  float *idx_keys = nullptr;    // [10][max][128]
  float *idx_pooled = nullptr;  // [10][max/4][128]
  uint32_t pooled_n = 0;
  int32_t ple_hist[2] = {int32_t(model::kPleEos), int32_t(model::kPleEos)};
  bool poisoned = false;
  uint32_t *mrope_pos = nullptr;  // [max][3] (T, H, W)
  uint32_t mrope_cursor = 0;
  uint32_t kv_f16 = 0;            // 1: `kv` holds f16 values (QWEN4_KV_F16=1), 0: f32 values
};

const void *mega_kernel();
const void *stage_kernel();
void control_apply(float *h, uint32_t rows, const float *v, float sum_squares, uint32_t op, float strength);

struct LaunchResult {
  uint32_t status, site, wg, watchdog_stopped;
};

class Engine {
 public:
  explicit Engine(double watchdog_deadline_s);
  ~Engine();
  LaunchResult launch_fused(const Stage *ds, uint32_t n, int grid, uint32_t skip, const StageBytes *bytes);
  LaunchResult launch_each(const Stage *ds, uint32_t n);
  void round_gdn_bf16(Context *c);

 private:
  void make_event();
  LaunchResult result();
  ControlBlock cb_;
  Watchdog wd_;
  hipEvent_t launched_ev_ = nullptr;
};

}  // namespace qwen4
