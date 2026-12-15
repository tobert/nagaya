// SPDX-License-Identifier: MIT
// Runtime rails for the Qwen4 megakernel: control block, bounded spins, grid barrier, event ring,
// watchdog. Host and device declarations; device code lives in device.h.
// All C++ symbols live in namespace qwen4 and all extern "C" symbols are prefixed qwen4_* so
// libqwen4engine.a and libqwen38engine.a link cleanly into the same binary.
#pragma once
#include <hip/hip_runtime.h>

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string>
#include <thread>

#define QWEN4_HIP_CHECK(expr)                                                                            \
  do {                                                                                                   \
    hipError_t hip_e_ = (expr);                                                                          \
    if (hip_e_ != hipSuccess) {                                                                          \
      fprintf(stderr, "%s:%d: %s -> %s\n", __FILE__, __LINE__, #expr, hipGetErrorString(hip_e_));        \
      abort();                                                                                           \
    }                                                                                                    \
  } while (0)

#define QWEN4_HIP_DIE(...)                                  \
  do {                                                      \
    fprintf(stderr, "%s:%d: ", __FILE__, __LINE__);         \
    fprintf(stderr, __VA_ARGS__);                           \
    fputc('\n', stderr);                                    \
    abort();                                                \
  } while (0)

namespace qwen4 {

// Why a kernel stopped early. The first nonzero status wins (atomicCAS from 0).
enum Status : uint32_t {
  kOk = 0,
  kAborted = 1,       // the host set Control::abort
  kSpinTimeout = 2,   // a bounded spin ran out of time
  // Device traps (trap.h: QWEN4_HIP_TRAP records one of these, with the site, then traps; the host reports it).
  kTrapActRange = 16, // mm: an activation beyond f16/bf16 range, or NaN/inf
  kTrapBadArgs,       // an op's precondition on its arguments
  kTrapMoeRoute,      // moe router: nothing selectable (NaN probabilities)
  kTrapMoeGroup,      // moe group: too many assignments, or an expert index out of range
  kTrapMoeTotal,      // moe_check_total: corrupt group data
  kTrapAttnSelect,    // attention selection: NaN/negative block score or emission mismatch
  kTrapAttnNoSel,     // attention attend: token with no selected cells
  kTrapBadOp,         // dispatcher default: unknown op or weight type
  kTrapKvRange,       // attention prep: a K or V value past the f16 range of the f16 cache (QWEN4_KV_F16=1)
  kTrapLast = kTrapKvRange,
};
constexpr uint32_t kTrapFirst = kTrapActRange;
const char *status_name(uint32_t s);  // async-signal-safe

struct Control {
  uint32_t abort;       // nonzero: every spin returns and the kernel exits
  uint32_t status;      // first failure (Status)
  uint32_t status_wg;   // workgroup that recorded it
  uint32_t status_site; // caller-chosen site id
};

Control *trap_sink_install();
bool trap_sink_installed();
size_t trap_report_format(const Control &c, char *buf, size_t cap);

// Device-memory barrier state (agent-scope atomics, cached in L2, not host memory).
struct Barrier {
  uint32_t count;
  uint32_t generation;
};

// Default bound for a spin: 1 s at 100 MHz wall clock, well under the gfx ring timeout.
constexpr uint64_t kWallHz = 100'000'000;
constexpr uint64_t kDefaultSpinTicks = kWallHz;  // 1 s
constexpr uint64_t kMaxSpinTicks = kWallHz;

struct EventRecord {
  uint32_t seq;
  uint32_t pass;
  uint16_t stage;
  uint16_t layer;
  uint32_t wg;
  uint64_t t_begin;
  uint64_t t_end;
  uint32_t payload[8];
};
static_assert(sizeof(EventRecord) == 64);

struct alignas(128) RingLaneHeader {
  uint64_t head;
  uint64_t tail;
};

struct EventRingView {
  EventRecord *records;
  RingLaneHeader *headers;
  uint32_t lanes;
  uint32_t capacity;
};

class ControlBlock {
 public:
  ControlBlock();
  ~ControlBlock();
  ControlBlock(const ControlBlock &) = delete;
  Control *host() { return c_; }
  Control *device() { return c_; }
  Barrier *barrier() { return b_; }
  void reset();
  void begin_pass();
  void end_pass();
  void request_abort() { __atomic_store_n(&c_->abort, 1u, __ATOMIC_RELEASE); }
  uint32_t status() const { return __atomic_load_n(&c_->status, __ATOMIC_ACQUIRE); }

 private:
  Control *c_ = nullptr;
  Barrier *b_ = nullptr;
  bool clean_ = false;
};

int max_coop_grid(const void *kernel, int block, size_t lds);
void launch_coop(const void *kernel, int grid, int block, void **args, size_t lds, hipStream_t s);

struct WatchdogConfig {
  double deadline_s = 30.0;
  double grace_s = 3.0;
  uint64_t mem_floor_bytes = 12ull << 30;
  double poll_s = 0.05;
};

class Watchdog {
 public:
  Watchdog(ControlBlock &cb, WatchdogConfig cfg, bool armed = true);
  ~Watchdog();
  Watchdog(const Watchdog &) = delete;
  void begin();
  void finish();
  void arm(hipEvent_t launched) { launched_.store(launched, std::memory_order_release); }
  std::string reason() const;

 private:
  enum class State { kIdle, kWatching, kStopping };
  void run();
  void watch(std::unique_lock<std::mutex> &lk);
  ControlBlock &cb_;
  WatchdogConfig cfg_;
  std::atomic<int> reason_{0};
  std::atomic<hipEvent_t> launched_{nullptr};
  std::mutex m_;
  std::condition_variable cv_, idle_cv_;
  State state_ = State::kIdle;
  bool quit_ = false;
  std::thread t_;
};

uint64_t mem_available_bytes();

}  // namespace qwen4
