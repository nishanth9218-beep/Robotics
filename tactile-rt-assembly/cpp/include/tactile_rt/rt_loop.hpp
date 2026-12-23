#pragma once

#include <array>
#include <atomic>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace tactile_rt {

struct CycleTiming {
  uint64_t cycle_index{0};
  int64_t wakeup_jitter_ns{0};   // actual_start - scheduled_wakeup
  int64_t compute_ns{0};         // callback_end - actual_start
  int64_t total_cycle_ns{0};     // actual_end - scheduled_wakeup
};

struct LatencySummary {
  std::string platform{"unknown"};
  bool rt_scheduling_active{false};
  uint64_t total_cycles{0};
  uint64_t deadline_misses{0};
  double min_jitter_us{0.0};
  double p50_jitter_us{0.0};
  double p95_jitter_us{0.0};
  double p99_jitter_us{0.0};
  double p999_jitter_us{0.0};
  double max_jitter_us{0.0};
  double max_abs_jitter_us{0.0};
  double p99_compute_us{0.0};
  double max_compute_us{0.0};
};

/// Pre-allocated latency recorder for zero-malloc cycle profiling.
class LatencyProfiler {
 public:
  static constexpr size_t kHistogramBuckets = 1000;  // 0..999 us in 1 us bins

  explicit LatencyProfiler(size_t reserve_cycles = 100000);

  void Record(const CycleTiming& timing) noexcept;
  [[nodiscard]] LatencySummary Summarize(
      uint64_t period_ns,
      const std::string& platform,
      bool rt_active) const;

  bool ExportCsv(const std::string& path) const;
  bool ExportHistogramCsv(const std::string& path) const;

 private:
  std::vector<CycleTiming> samples_;
  size_t count_{0};
  std::array<uint64_t, kHistogramBuckets> abs_jitter_hist_us_{};
  uint64_t overflow_hist_count_{0};
};

struct RtLoopConfig {
  uint64_t period_ns{1'000'000};  // 1 kHz = 1,000,000 ns
  int cpu_core{2};
  int sched_priority{90};
  bool enable_rt_scheduling{true};
  bool lock_memory{true};
};

/// Deterministic periodic loop runner using PREEMPT_RT primitives on Linux and Mach wait on macOS.
class RtLoopRunner {
 public:
  explicit RtLoopRunner(const RtLoopConfig& config = RtLoopConfig{}, size_t profile_capacity = 100000);

  using StepCallback = std::function<void(uint64_t cycle_index, const CycleTiming& last_timing)>;

  LatencySummary RunCycles(uint64_t num_cycles, const StepCallback& callback);
  LatencySummary RunUntilStop(const std::atomic<bool>& running, const StepCallback& callback);

  [[nodiscard]] const LatencyProfiler& profiler() const noexcept { return profiler_; }

 private:
  bool ConfigureThreadRealtime(std::string& platform_out);

  RtLoopConfig config_;
  LatencyProfiler profiler_;
};

}  // namespace tactile_rt
