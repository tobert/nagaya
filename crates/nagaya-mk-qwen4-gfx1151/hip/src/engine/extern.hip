// SPDX-License-Identifier: MIT
// Extern C ABI for the Qwen4 engine (all symbols prefixed qwen4_*).
#include <cstddef>
#include <cstdint>

#include "engine.h"

using namespace qwen4;

static_assert(sizeof(bool) == 1, "bool, which Rust's bool is");
static_assert(sizeof(Context) == 88, "Context, Qwen4Context in Rust");
static_assert(offsetof(Context, n) == 0, "Context.n");
static_assert(offsetof(Context, max) == 4, "Context.max");
static_assert(offsetof(Context, gdn_state) == 8, "Context.gdn_state");
static_assert(offsetof(Context, gdn_conv) == 16, "Context.gdn_conv");
static_assert(offsetof(Context, ple_conv) == 24, "Context.ple_conv");
static_assert(offsetof(Context, kv) == 32, "Context.kv");
static_assert(offsetof(Context, idx_keys) == 40, "Context.idx_keys");
static_assert(offsetof(Context, idx_pooled) == 48, "Context.idx_pooled");
static_assert(offsetof(Context, pooled_n) == 56, "Context.pooled_n");
static_assert(offsetof(Context, ple_hist) == 60, "Context.ple_hist");
static_assert(offsetof(Context, poisoned) == 68, "Context.poisoned");
static_assert(offsetof(Context, mrope_pos) == 72, "Context.mrope_pos");
static_assert(offsetof(Context, mrope_cursor) == 80, "Context.mrope_cursor");
static_assert(offsetof(Context, kv_f16) == 84, "Context.kv_f16");
static_assert(model::kVocab == 248320, "spec.rs VOCAB");
static_assert(model::kMaxPassTokens == 256, "spec.rs MAX_PASS_TOKENS");
static_assert(model::kMaxContext == 1048576, "spec.rs MAX_CONTEXT");

static_assert(sizeof(LaunchResult) == 16, "LaunchResult, Qwen4Launch in Rust");
static_assert(offsetof(LaunchResult, status) == 0, "LaunchResult.status");
static_assert(offsetof(LaunchResult, site) == 4, "LaunchResult.site");
static_assert(offsetof(LaunchResult, wg) == 8, "LaunchResult.wg");
static_assert(offsetof(LaunchResult, watchdog_stopped) == 12, "LaunchResult.watchdog_stopped");

extern "C" {
void *qwen4_engine_open(double watchdog_deadline_s) { return new Engine(watchdog_deadline_s); }
void qwen4_ctx_round_gdn_bf16(void *e, void *c) { static_cast<Engine *>(e)->round_gdn_bf16(static_cast<Context *>(c)); }
// `bytes` is null, or one StageBytes for each stage of `ds` for the QWEN4_PROFILE=1 profile.
void qwen4_launch_fused(void *e, const Stage *ds, uint32_t n, int grid, uint32_t skip, LaunchResult *out,
                        const StageBytes *bytes) {
  *out = static_cast<Engine *>(e)->launch_fused(ds, n, grid, skip, bytes);
}
void qwen4_launch_each(void *e, const Stage *ds, uint32_t n, LaunchResult *out) {
  *out = static_cast<Engine *>(e)->launch_each(ds, n);
}
void qwen4_control_apply(float *h, uint32_t rows, const float *v, float sum_squares, uint32_t op, float strength) {
  control_apply(h, rows, v, sum_squares, op, strength);
}
int qwen4_max_coop_grid() { return max_coop_grid(mega_kernel(), kBlockThreads, 0); }
const char *qwen4_status_name(uint32_t status) { return status_name(status); }
}
