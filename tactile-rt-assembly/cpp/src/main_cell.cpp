#include <cmath>
#include <cstdlib>
#include <iostream>
#include <string>

#include "tactile_rt/insertion_pipeline.hpp"
#include "tactile_rt/rt_loop.hpp"
#include "tactile_rt/spsc_ring_buffer.hpp"

namespace {

struct TelemetrySample {
  uint64_t cycle{0};
  int64_t jitter_ns{0};
  int64_t compute_ns{0};
  double fz{0.0};
};

void PrintUsage() {
  std::cout << "Usage: tactile_rt_cell [--cycles N] [--policy PATH] [--csv PATH] [--hist PATH] [--no-rt]\n";
}

}  // namespace

int main(int argc, char** argv) {
  uint64_t num_cycles = 5000;
  std::string policy_path;
  std::string csv_path;
  std::string hist_path;
  bool enable_rt = true;

  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--cycles" && i + 1 < argc) {
      num_cycles = std::stoull(argv[++i]);
    } else if (arg == "--policy" && i + 1 < argc) {
      policy_path = argv[++i];
    } else if (arg == "--csv" && i + 1 < argc) {
      csv_path = argv[++i];
    } else if (arg == "--hist" && i + 1 < argc) {
      hist_path = argv[++i];
    } else if (arg == "--no-rt") {
      enable_rt = false;
    } else if (arg == "--help") {
      PrintUsage();
      return 0;
    }
  }

  tactile_rt::PipelineConfig pcfg{};
  pcfg.policy_decimation = 1;  // Stress-test residual inference inside every 1 kHz cycle
  tactile_rt::InsertionPipeline pipeline(pcfg);
  if (!policy_path.empty()) {
    if (!pipeline.LoadResidualPolicy(policy_path)) {
      std::cerr << "Warning: failed to load residual policy from " << policy_path << "\n";
    }
  }

  tactile_rt::Pose6D start_pose{};
  start_pose.position = Eigen::Vector3d(0.0, 0.0, 0.008);
  pipeline.Reset(start_pose);

  tactile_rt::RtLoopConfig rt_cfg{};
  rt_cfg.period_ns = 1'000'000;  // 1 kHz
  rt_cfg.enable_rt_scheduling = enable_rt;

  tactile_rt::RtLoopRunner runner(rt_cfg, num_cycles);
  tactile_rt::SpscRingBuffer<TelemetrySample, 1024> ring;

  tactile_rt::SensorInput sensor{};
  sensor.ee_pose = start_pose;
  volatile double sink = 0.0;

  const auto summary = runner.RunCycles(num_cycles, [&](uint64_t cycle, const tactile_rt::CycleTiming& prev) {
    const double t = static_cast<double>(cycle) * 0.001;
    sensor.sim_time_s = t;
    sensor.ft_wrench.force = Eigen::Vector3d(
        1.2 * std::sin(20.0 * t),
        1.2 * std::cos(20.0 * t),
        -5.0 - 0.5 * std::sin(5.0 * t));
    for (size_t k = 0; k < 16; ++k) {
      sensor.tactile.taxels[k] = 0.4 + 0.1 * std::sin(t + static_cast<double>(k));
    }

    const auto out = pipeline.Step(sensor);
    sink = out.command_wrench.force.z();
    TelemetrySample sample{cycle, prev.wakeup_jitter_ns, prev.compute_ns, sink};
    ring.TryPush(sample);
  });

  if (!csv_path.empty()) {
    runner.profiler().ExportCsv(csv_path);
  }
  if (!hist_path.empty()) {
    runner.profiler().ExportHistogramCsv(hist_path);
  }

  std::cout << "=== tactile_rt_cell 1 kHz Summary ===\n"
            << "platform=" << summary.platform
            << " rt_active=" << (summary.rt_scheduling_active ? "true" : "false") << "\n"
            << "cycles=" << summary.total_cycles
            << " deadline_misses=" << summary.deadline_misses << "\n"
            << "abs_jitter_us: p50=" << summary.p50_jitter_us
            << " p95=" << summary.p95_jitter_us
            << " p99=" << summary.p99_jitter_us
            << " p99.9=" << summary.p999_jitter_us
            << " max=" << summary.max_abs_jitter_us << "\n"
            << "compute_us: p99=" << summary.p99_compute_us
            << " max=" << summary.max_compute_us << "\n";
  return 0;
}
