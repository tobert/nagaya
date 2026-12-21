// SPDX-License-Identifier: MIT
#include "rt.h"

#define QWEN4_HIP_TRAP_NO_BINDER
#include "trap.h"

#include <signal.h>
#include <unistd.h>

#include <chrono>
#include <cstring>
#include <fstream>
#include <map>
#include <tuple>

namespace qwen4 {

const char *status_name(uint32_t s) {
  switch (s) {
    case kOk: return "ok";
    case kAborted: return "aborted";
    case kSpinTimeout: return "spin-timeout";
    case kTrapActRange: return "trap-activation-range";
    case kTrapBadArgs: return "trap-bad-args";
    case kTrapMoeRoute: return "trap-moe-route";
    case kTrapMoeGroup: return "trap-moe-group";
    case kTrapMoeTotal: return "trap-moe-total";
    case kTrapAttnSelect: return "trap-attn-select";
    case kTrapAttnNoSel: return "trap-attn-no-selection";
    case kTrapBadOp: return "trap-bad-op";
    case kTrapKvRange: return "trap-kv-f16-range";
  }
  return "unknown";
}

const char *trap_file_name(uint32_t file) {
  switch (file) {
    case kTrapFileMm: return "mm.h";
    case kTrapFileSmall: return "small.h";
    case kTrapFileMoe: return "moe.h";
    case kTrapFileAttn: return "attn.h";
    case kTrapFileStage: return "stage.h";
  }
  return "unknown-file";
}

namespace {
constexpr int kMaxBinders = 64;
std::atomic<void (*)(Control *)> g_binders[kMaxBinders];
std::atomic<int> g_nbinders{0};
std::atomic<Control *> g_trap_record{nullptr};
struct sigaction g_old_abrt;
std::mutex g_sink_m;
int g_bound = 0;

struct Out {
  char *b;
  size_t cap, n = 0;
  void str(const char *s) {
    while (*s && n + 1 < cap) b[n++] = *s++;
  }
  void num(uint64_t v) {
    char t[24];
    int k = 0;
    do t[k++] = char('0' + v % 10), v /= 10;
    while (v);
    while (k && n + 1 < cap) b[n++] = t[--k];
  }
};

void on_sigabrt(int sig, siginfo_t *info, void *ctx) {
  Control *c = g_trap_record.load(std::memory_order_acquire);
  if (c != nullptr) {
    char buf[192];
    const size_t n = trap_report_format(*c, buf, sizeof buf);
    if (n) {
      ssize_t w = write(2, buf, n);
      (void)w;
    }
  }
  if (g_old_abrt.sa_flags & SA_SIGINFO) {
    if (g_old_abrt.sa_sigaction) g_old_abrt.sa_sigaction(sig, info, ctx);
  } else if (g_old_abrt.sa_handler != SIG_DFL && g_old_abrt.sa_handler != SIG_IGN && g_old_abrt.sa_handler) {
    g_old_abrt.sa_handler(sig);
  }
}
}  // namespace

void trap_register_binder(void (*bind)(Control *)) {
  const int i = g_nbinders.fetch_add(1);
  if (i >= kMaxBinders) QWEN4_HIP_DIE("qwen4 trap: more than %d translation units with device traps", kMaxBinders);
  g_binders[i].store(bind);
}

size_t trap_report_format(const Control &c, char *buf, size_t cap) {
  const uint32_t status = __atomic_load_n(&c.status, __ATOMIC_ACQUIRE);
  if (status < kTrapFirst || status > kTrapLast) return 0;
  const uint32_t site = __atomic_load_n(&c.status_site, __ATOMIC_ACQUIRE),
                 wg = __atomic_load_n(&c.status_wg, __ATOMIC_RELAXED);
  Out o{buf, cap};
  o.str("qwen4 device trap: ");
  o.str(status_name(status));
  o.str(" at site ");
  o.str(trap_file_name(site >> 16));
  o.str(":");
  o.num(site & 0xffff);
  o.str(" (wg ");
  o.num(wg);
  o.str(")\n");
  return o.n;
}

Control *trap_sink_install() {
  std::lock_guard<std::mutex> lk(g_sink_m);
  Control *c = g_trap_record.load();
  if (c == nullptr) {
    QWEN4_HIP_CHECK(hipHostMalloc((void **)&c, sizeof(Control), hipHostMallocCoherent));
    c->abort = c->status = c->status_wg = c->status_site = 0;
    struct sigaction sa {};
    sa.sa_sigaction = on_sigabrt;
    sa.sa_flags = SA_SIGINFO;
    sigemptyset(&sa.sa_mask);
    if (sigaction(SIGABRT, &sa, &g_old_abrt) != 0) QWEN4_HIP_DIE("qwen4 trap: sigaction(SIGABRT) failed");
    g_trap_record.store(c, std::memory_order_release);
  }
  const int n = g_nbinders.load();
  for (; g_bound < n; ++g_bound) g_binders[g_bound].load()(c);
  return c;
}

bool trap_sink_installed() { return g_trap_record.load(std::memory_order_acquire) != nullptr; }

// ---- control block ----
ControlBlock::ControlBlock() {
  QWEN4_HIP_CHECK(hipHostMalloc((void **)&c_, sizeof(Control), hipHostMallocCoherent));
  QWEN4_HIP_CHECK(hipMalloc((void **)&b_, sizeof(Barrier)));
  reset();
}

ControlBlock::~ControlBlock() {
  (void)hipHostFree(c_);
  (void)hipFree(b_);
}

void ControlBlock::reset() {
  __atomic_store_n(&c_->abort, 0u, __ATOMIC_RELAXED);
  __atomic_store_n(&c_->status_wg, 0u, __ATOMIC_RELAXED);
  __atomic_store_n(&c_->status_site, 0u, __ATOMIC_RELAXED);
  __atomic_store_n(&c_->status, 0u, __ATOMIC_RELEASE);
  QWEN4_HIP_CHECK(hipMemset(b_, 0, sizeof(Barrier)));
  QWEN4_HIP_CHECK(hipDeviceSynchronize());
  clean_ = true;
}

void ControlBlock::begin_pass() {
  if (!clean_) {
    reset();
    return;
  }
  __atomic_store_n(&c_->abort, 0u, __ATOMIC_RELAXED);
  __atomic_store_n(&c_->status_wg, 0u, __ATOMIC_RELAXED);
  __atomic_store_n(&c_->status_site, 0u, __ATOMIC_RELAXED);
  __atomic_store_n(&c_->status, 0u, __ATOMIC_RELEASE);
}

void ControlBlock::end_pass() { clean_ = status() == kOk; }

// ---- cooperative launch ----
int max_coop_grid(const void *kernel, int block, size_t lds) {
  static std::mutex m;
  static std::map<std::tuple<int, const void *, int, size_t>, int> cache;
  int dev = 0, sms = 0, per_sm = 0;
  QWEN4_HIP_CHECK(hipGetDevice(&dev));
  const auto key = std::make_tuple(dev, kernel, block, lds);
  std::lock_guard<std::mutex> lk(m);
  auto it = cache.find(key);
  if (it != cache.end()) return it->second;
  QWEN4_HIP_CHECK(hipDeviceGetAttribute(&sms, hipDeviceAttributeMultiprocessorCount, dev));
  QWEN4_HIP_CHECK(hipOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kernel, block, lds));
  return cache[key] = sms * per_sm;
}

void launch_coop(const void *kernel, int grid, int block, void **args, size_t lds, hipStream_t s) {
  const int max = max_coop_grid(kernel, block, lds);
  if (grid <= 0 || grid > max)
    QWEN4_HIP_DIE("qwen4 cooperative grid %d outside 1..%d (block %d, lds %zu)", grid, max, block, lds);
  QWEN4_HIP_CHECK(hipLaunchCooperativeKernel(kernel, dim3(grid), dim3(block), args, lds, s));
}

// ---- watchdog ----
uint64_t mem_available_bytes() {
  std::ifstream f("/proc/meminfo");
  std::string key;
  uint64_t kb = 0;
  std::string unit;
  while (f >> key >> kb >> unit) {
    if (key == "MemAvailable:") return kb * 1024;
  }
  QWEN4_HIP_DIE("MemAvailable not found in /proc/meminfo");
}

Watchdog::Watchdog(ControlBlock &cb, WatchdogConfig cfg, bool armed) : cb_(cb), cfg_(cfg) {
  if (cfg_.grace_s * kWallHz <= double(kMaxSpinTicks))
    QWEN4_HIP_DIE("watchdog grace %.2f s must outlast the longest device spin bound (%.2f s)", cfg_.grace_s,
                  double(kMaxSpinTicks) / kWallHz);
  t_ = std::thread([this] { run(); });
  if (armed) begin();
}

Watchdog::~Watchdog() {
  finish();
  {
    std::lock_guard<std::mutex> lk(m_);
    quit_ = true;
  }
  cv_.notify_all();
  if (t_.joinable()) t_.join();
}

void Watchdog::begin() {
  {
    std::lock_guard<std::mutex> lk(m_);
    if (state_ != State::kIdle) QWEN4_HIP_DIE("watchdog: begin() while a watch is still open (finish() first)");
    reason_.store(0);
    launched_.store(nullptr);
    state_ = State::kWatching;
  }
  cv_.notify_all();
}

void Watchdog::finish() {
  std::unique_lock<std::mutex> lk(m_);
  if (state_ == State::kIdle) return;
  state_ = State::kStopping;
  cv_.notify_all();
  idle_cv_.wait(lk, [&] { return state_ == State::kIdle; });
}

std::string Watchdog::reason() const {
  switch (reason_.load()) {
    case 1: return "deadline";
    case 2: return "memory";
  }
  return "";
}

void Watchdog::run() {
  std::unique_lock<std::mutex> lk(m_);
  for (;;) {
    cv_.wait(lk, [&] { return quit_ || state_ != State::kIdle; });
    if (quit_) return;
    if (state_ == State::kWatching) watch(lk);
    state_ = State::kIdle;
    idle_cv_.notify_all();
  }
}

void Watchdog::watch(std::unique_lock<std::mutex> &lk) {
  using clk = std::chrono::steady_clock;
  const auto t0 = clk::now();
  auto secs = [&] { return std::chrono::duration<double>(clk::now() - t0).count(); };
  double aborted_at = -1;
  bool warned_live = false;
  while (state_ == State::kWatching && !quit_) {
    lk.unlock();
    const double t = secs();
    if (aborted_at < 0) {
      int why = 0;
      if (t > cfg_.deadline_s) why = 1;
      else if (mem_available_bytes() < cfg_.mem_floor_bytes) why = 2;
      if (why) {
        reason_ = why;
        aborted_at = t;
        fprintf(stderr, "qwen4 watchdog: %s at %.2f s; setting abort\n",
                why == 1 ? "deadline" : "MemAvailable below floor", t);
        cb_.request_abort();
      }
    } else if (t - aborted_at > cfg_.grace_s) {
      hipEvent_t ev = launched_.load(std::memory_order_acquire);
      if (ev != nullptr && hipEventQuery(ev) == hipErrorNotReady) {
        if (!warned_live) {
          fprintf(stderr, "qwen4 watchdog: a kernel is still running %.2f s after abort; not killing, waiting for it\n",
                  t - aborted_at);
          warned_live = true;
        }
      } else if (warned_live) {
        warned_live = false;
        aborted_at = t;
      } else {
        fprintf(stderr, "qwen4 watchdog: host still not finished %.2f s after abort; killing pid %d\n",
                t - aborted_at, getpid());
        fflush(stderr);
        kill(getpid(), SIGKILL);
      }
    }
    lk.lock();
    cv_.wait_for(lk, std::chrono::duration<double>(cfg_.poll_s), [&] { return state_ != State::kWatching || quit_; });
  }
}

}  // namespace qwen4

// Thin runtime calls for the Qwen4 Rust host. Prefixed qwen4_rt_* to avoid colliding with qwen38's hip_rt_*.
extern "C" {
void qwen4_rt_host_register(void *p, uint64_t n) {
  QWEN4_HIP_CHECK(hipHostRegister(p, n, hipExtHostRegisterCoarseGrained));
}
void qwen4_rt_host_unregister(void *p) { QWEN4_HIP_CHECK(hipHostUnregister(p)); }
void *qwen4_rt_host_malloc(uint64_t n) {
  void *p = nullptr;
  QWEN4_HIP_CHECK(hipHostMalloc(&p, n, hipHostMallocDefault));
  return p;
}
void qwen4_rt_host_free(void *p) { QWEN4_HIP_CHECK(hipHostFree(p)); }
void *qwen4_rt_malloc(uint64_t n) {
  void *p = nullptr;
  QWEN4_HIP_CHECK(hipMalloc(&p, n));
  return p;
}
void qwen4_rt_free(void *p) { QWEN4_HIP_CHECK(hipFree(p)); }
void qwen4_rt_memset(void *p, int value, uint64_t n) { QWEN4_HIP_CHECK(hipMemset(p, value, n)); }
void qwen4_rt_memcpy(void *dst, const void *src, uint64_t n, uint32_t kind) {
  QWEN4_HIP_CHECK(hipMemcpy(dst, src, n, hipMemcpyKind(kind)));
}
void qwen4_rt_memcpy_2d(void *dst, uint64_t dpitch, const void *src, uint64_t spitch, uint64_t width, uint64_t height,
                        uint32_t kind) {
  QWEN4_HIP_CHECK(hipMemcpy2D(dst, dpitch, src, spitch, width, height, hipMemcpyKind(kind)));
}
}
