#include "tactile_rt/rt_loop.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <thread>

#ifdef __linux__
#include <errno.h>
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#include <time.h>
#endif

#ifdef __APPLE__
#include <mach/mach.h>
#include <mach/mach_time.h>
#include <pthread.h>
#endif

namespace tactile_rt {

namespace {

#ifdef __linux__
int64_t NowNs() noexcept {
  struct timespec ts {};
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return static_cast<int64_t>(ts.tv_sec) * 1'000'000'000LL + static_cast<int64_t>(ts.tv_nsec);
}
#endif

double Percentile(std::vector<double>& sorted_vals, double pct) {
  if (sorted_vals.empty()) {
    return 0.0;
  }
  const double idx = (pct / 100.0) * static_cast<double>(sorted_vals.size() - 1);
  const size_t lo = static_cast<size_t>(std::floor(idx));
  const size_t hi = static_cast<size_t>(std::ceil(idx));
  if (lo == hi) {
    return sorted_vals[lo];
  }
  const double frac = idx - static_cast<double>(lo);
  return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac;
}

}  // namespace

LatencyProfiler::LatencyProfiler(size_t reserve_cycles)
    : samples_(reserve_cycles) {
  abs_jitter_hist_us_.fill(0);
}

void LatencyProfiler::Record(const CycleTiming& timing) noexcept {
  if (count_ < samples_.size()) {
    samples_[count_] = timing;
  }
  ++count_;
  const int64_t abs_us = std::llabs(timing.wakeup_jitter_ns) / 1000;
  if (static_cast<size_t>(abs_us) < kHistogramBuckets) {
    ++abs_jitter_hist_us_[static_cast<size_t>(abs_us)];
  } else {
    ++overflow_hist_count_;
  }
}

LatencySummary LatencyProfiler::Summarize(
    uint64_t period_ns,
    const std::string& platform,
    bool rt_active) const {
  LatencySummary s{};
  s.platform = platform;
  s.rt_scheduling_active = rt_active;
  const size_t n = std::min(count_, samples_.size());
  s.total_cycles = n;
  if (n == 0) {
    return s;
  }

  std::vector<double> jitters_us;
  std::vector<double> abs_jitters_us;
  std::vector<double> computes_us;
  jitters_us.reserve(n);
  abs_jitters_us.reserve(n);
  computes_us.reserve(n);

  uint64_t misses = 0;
  for (size_t i = 0; i < n; ++i) {
    const double j_us = static_cast<double>(samples_[i].wakeup_jitter_ns) * 1e-3;
    const double c_us = static_cast<double>(samples_[i].compute_ns) * 1e-3;
    jitters_us.push_back(j_us);
    abs_jitters_us.push_back(std::abs(j_us));
    computes_us.push_back(c_us);
    if (samples_[i].total_cycle_ns > static_cast<int64_t>(period_ns)) {
      ++misses;
    }
  }

  std::sort(jitters_us.begin(), jitters_us.end());
  std::sort(abs_jitters_us.begin(), abs_jitters_us.end());
  std::sort(computes_us.begin(), computes_us.end());

  s.deadline_misses = misses;
  s.min_jitter_us = jitters_us.front();
  s.p50_jitter_us = Percentile(abs_jitters_us, 50.0);
  s.p95_jitter_us = Percentile(abs_jitters_us, 95.0);
  s.p99_jitter_us = Percentile(abs_jitters_us, 99.0);
  s.p999_jitter_us = Percentile(abs_jitters_us, 99.9);
  s.max_jitter_us = jitters_us.back();
  s.max_abs_jitter_us = abs_jitters_us.back();
  s.p99_compute_us = Percentile(computes_us, 99.0);
  s.max_compute_us = computes_us.back();
  return s;
}

bool LatencyProfiler::ExportCsv(const std::string& path) const {
  std::ofstream ofs(path);
  if (!ofs.is_open()) {
    return false;
  }
  ofs << "cycle_index,wakeup_jitter_ns,compute_ns,total_cycle_ns\n";
  const size_t n = std::min(count_, samples_.size());
  for (size_t i = 0; i < n; ++i) {
    ofs << samples_[i].cycle_index << ","
        << samples_[i].wakeup_jitter_ns << ","
        << samples_[i].compute_ns << ","
        << samples_[i].total_cycle_ns << "\n";
  }
  return true;
}

bool LatencyProfiler::ExportHistogramCsv(const std::string& path) const {
  std::ofstream ofs(path);
  if (!ofs.is_open()) {
    return false;
  }
  ofs << "bucket_us,count\n";
  for (size_t i = 0; i < kHistogramBuckets; ++i) {
    if (abs_jitter_hist_us_[i] > 0) {
      ofs << i << "," << abs_jitter_hist_us_[i] << "\n";
    }
  }
  if (overflow_hist_count_ > 0) {
    ofs << "1000+," << overflow_hist_count_ << "\n";
  }
  return true;
}

RtLoopRunner::RtLoopRunner(const RtLoopConfig& config, size_t profile_capacity)
    : config_(config), profiler_(profile_capacity) {}

bool RtLoopRunner::ConfigureThreadRealtime(std::string& platform_out) {
#ifdef __linux__
  platform_out = "linux_preempt_rt";
  bool rt_ok = true;
  if (config_.lock_memory) {
    if (mlockall(MCL_CURRENT | MCL_FUTURE) != 0) {
      rt_ok = false;
    }
  }
  if (config_.cpu_core >= 0) {
    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
    CPU_SET(config_.cpu_core, &cpuset);
    if (pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &cpuset) != 0) {
      rt_ok = false;
    }
  }
  if (config_.enable_rt_scheduling) {
    struct sched_param param {};
    param.sched_priority = config_.sched_priority;
    if (pthread_setschedparam(pthread_self(), SCHED_FIFO, &param) != 0) {
      rt_ok = false;
    }
  }
  return rt_ok;
#elif defined(__APPLE__)
  platform_out = "macos_mach_wait";
  if (config_.enable_rt_scheduling) {
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
  }
  return false;  // macOS does not provide hard Linux PREEMPT_RT SCHED_FIFO guarantees
#else
  platform_out = "generic_posix";
  return false;
#endif
}

LatencySummary RtLoopRunner::RunCycles(uint64_t num_cycles, const StepCallback& callback) {
  std::string platform;
  const bool rt_active = ConfigureThreadRealtime(platform);

#ifdef __linux__
  struct timespec next_ts {};
  clock_gettime(CLOCK_MONOTONIC, &next_ts);
  auto add_ns = [](struct timespec& ts, uint64_t ns) {
    ts.tv_nsec += static_cast<long>(ns);
    while (ts.tv_nsec >= 1'000'000'000L) {
      ts.tv_nsec -= 1'000'000'000L;
      ts.tv_sec += 1;
    }
  };
  auto to_ns = [](const struct timespec& ts) -> int64_t {
    return static_cast<int64_t>(ts.tv_sec) * 1'000'000'000LL + static_cast<int64_t>(ts.tv_nsec);
  };

  CycleTiming last_timing{};
  for (uint64_t i = 0; i < num_cycles; ++i) {
    add_ns(next_ts, config_.period_ns);
    while (clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &next_ts, nullptr) == EINTR) {}
    const int64_t sched_ns = to_ns(next_ts);
    const int64_t start_ns = NowNs();
    callback(i, last_timing);
    const int64_t end_ns = NowNs();

    last_timing.cycle_index = i;
    last_timing.wakeup_jitter_ns = start_ns - sched_ns;
    last_timing.compute_ns = end_ns - start_ns;
    last_timing.total_cycle_ns = end_ns - sched_ns;
    profiler_.Record(last_timing);
  }
#elif defined(__APPLE__)
  mach_timebase_info_data_t tb{};
  mach_timebase_info(&tb);
  auto ns_to_mach = [&](int64_t ns) -> uint64_t {
    return static_cast<uint64_t>((static_cast<__int128>(ns) * tb.denom) / tb.numer);
  };
  auto mach_to_ns = [&](uint64_t ticks) -> int64_t {
    return static_cast<int64_t>((static_cast<__int128>(ticks) * tb.numer) / tb.denom);
  };

  uint64_t next_mach = mach_absolute_time();
  const uint64_t period_mach = ns_to_mach(static_cast<int64_t>(config_.period_ns));
  CycleTiming last_timing{};
  for (uint64_t i = 0; i < num_cycles; ++i) {
    next_mach += period_mach;
    mach_wait_until(next_mach);
    const uint64_t start_mach = mach_absolute_time();
    callback(i, last_timing);
    const uint64_t end_mach = mach_absolute_time();

    last_timing.cycle_index = i;
    last_timing.wakeup_jitter_ns = mach_to_ns(start_mach) - mach_to_ns(next_mach);
    last_timing.compute_ns = mach_to_ns(end_mach - start_mach);
    last_timing.total_cycle_ns = mach_to_ns(end_mach) - mach_to_ns(next_mach);
    profiler_.Record(last_timing);
  }
#else
  auto next_tp = std::chrono::steady_clock::now();
  const auto period = std::chrono::nanoseconds(config_.period_ns);
  CycleTiming last_timing{};
  for (uint64_t i = 0; i < num_cycles; ++i) {
    next_tp += period;
    std::this_thread::sleep_until(next_tp);
    const auto start_tp = std::chrono::steady_clock::now();
    callback(i, last_timing);
    const auto end_tp = std::chrono::steady_clock::now();

    last_timing.cycle_index = i;
    last_timing.wakeup_jitter_ns =
        std::chrono::duration_cast<std::chrono::nanoseconds>(start_tp - next_tp).count();
    last_timing.compute_ns =
        std::chrono::duration_cast<std::chrono::nanoseconds>(end_tp - start_tp).count();
    last_timing.total_cycle_ns =
        std::chrono::duration_cast<std::chrono::nanoseconds>(end_tp - next_tp).count();
    profiler_.Record(last_timing);
  }
#endif

  return profiler_.Summarize(config_.period_ns, platform, rt_active);
}

LatencySummary RtLoopRunner::RunUntilStop(const std::atomic<bool>& running, const StepCallback& callback) {
  std::string platform;
  const bool rt_active = ConfigureThreadRealtime(platform);
  auto next_tp = std::chrono::steady_clock::now();
  const auto period = std::chrono::nanoseconds(config_.period_ns);
  CycleTiming last_timing{};
  uint64_t i = 0;
  while (running.load(std::memory_order_acquire)) {
    next_tp += period;
    std::this_thread::sleep_until(next_tp);
    const auto start_tp = std::chrono::steady_clock::now();
    callback(i, last_timing);
    const auto end_tp = std::chrono::steady_clock::now();

    last_timing.cycle_index = i;
    last_timing.wakeup_jitter_ns =
        std::chrono::duration_cast<std::chrono::nanoseconds>(start_tp - next_tp).count();
    last_timing.compute_ns =
        std::chrono::duration_cast<std::chrono::nanoseconds>(end_tp - start_tp).count();
    last_timing.total_cycle_ns =
        std::chrono::duration_cast<std::chrono::nanoseconds>(end_tp - next_tp).count();
    profiler_.Record(last_timing);
    ++i;
  }
  return profiler_.Summarize(config_.period_ns, platform, rt_active);
}

}  // namespace tactile_rt
