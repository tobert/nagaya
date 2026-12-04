// SPDX-License-Identifier: MIT
// Device traps that name their failure site before trapping.
#pragma once
#include "rt.h"

namespace qwen4 {

enum TrapFile : uint32_t {
  kTrapFileNone = 0,
  kTrapFileMm = 1,
  kTrapFileSmall,
  kTrapFileMoe,
  kTrapFileAttn,
  kTrapFileStage,
  kTrapFileCount,
};
const char *trap_file_name(uint32_t file);  // async-signal-safe

// visibility("default"): required so hipMemcpyToSymbol can locate the global symbol in its code object.
static __device__ __attribute__((visibility("default"))) Control *g_qwen4_trap_ctl = nullptr;

[[maybe_unused]] static __device__ __attribute__((always_inline)) void trap_record(uint32_t status, uint32_t site) {
  Control *c = g_qwen4_trap_ctl;
  if (c == nullptr) return;
  uint32_t expected = 0;
  if (__hip_atomic_compare_exchange_strong(&c->status, &expected, status, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED,
                                           __HIP_MEMORY_SCOPE_SYSTEM)) {
    __hip_atomic_store(&c->status_wg, blockIdx.x, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    __hip_atomic_store(&c->status_site, site, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
  }
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "");
}

}  // namespace qwen4

#define QWEN4_HIP_TRAP(status, file)                                                                    \
  do {                                                                                                  \
    ::qwen4::trap_record((status), (uint32_t(file) << 16) | uint32_t(__LINE__));                        \
    __builtin_trap();                                                                                   \
  } while (0)

namespace qwen4 {
void trap_register_binder(void (*bind)(Control *));
[[maybe_unused]] static __host__ void trap_bind_this_tu(Control *c) {
  QWEN4_HIP_CHECK(hipMemcpyToSymbol(HIP_SYMBOL(g_qwen4_trap_ctl), &c, sizeof c));
}
}  // namespace qwen4

#if !defined(__HIP_DEVICE_COMPILE__) && !defined(QWEN4_HIP_TRAP_NO_BINDER)
namespace qwen4 {
namespace {
struct TrapBinderRegistration {
  TrapBinderRegistration() { trap_register_binder(&trap_bind_this_tu); }
};
[[maybe_unused]] const TrapBinderRegistration g_qwen4_trap_binder_registration;
}  // namespace
}  // namespace qwen4
#endif
