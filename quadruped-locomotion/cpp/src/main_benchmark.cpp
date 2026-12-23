#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <vector>

#include "locomotion/controller.hpp"

int main(int argc, char** argv) {
  locomotion::ControllerConfig cfg;
  cfg.policy_decimation = 1;  // Full neural stack (RMA + BlindTerrain + Actor + HIL) at 500 Hz
  locomotion::LocomotionController ctrl(cfg);

  if (argc > 1) {
    if (!ctrl.load_weights(argv[1])) {
      std::cerr << "Failed to load weights from " << argv[1] << "\n";
      return 1;
    }
    std::cout << "Loaded weights: " << argv[1] << "\n";
  } else {
    std::cout << "Running benchmark with zero-initialized weights (computes full FLOPs)\n";
  }

  constexpr int kWarmup = 500;
  constexpr int kIters = 10000;  // 20 seconds @ 500 Hz
  std::vector<double> latencies;
  latencies.reserve(kIters);

  locomotion::RobotState state{};
  state.projected_gravity = {0.0f, 0.0f, -1.0f};
  state.base_lin_acc = {0.0f, 0.0f, 9.81f};
  state.q = locomotion::DEFAULT_JOINT_POS;
  state.vel_cmd = {0.8f, 0.0f, 0.0f};

  for (int i = 0; i < kWarmup + kIters; ++i) {
    const float t = static_cast<float>(i) * locomotion::CONTROL_DT;
    for (int j = 0; j < locomotion::NUM_JOINTS; ++j) {
      state.q[j] = locomotion::DEFAULT_JOINT_POS[j] + 0.08f * std::sin(6.0f * t + 0.4f * j);
      state.dq[j] = 0.48f * std::cos(6.0f * t + 0.4f * j);
      state.tau_meas[j] = (j % 3 == 2) ? 7.5f : 2.5f;
    }
    state.base_ang_vel = {0.05f * std::sin(t), 0.04f * std::cos(t), 0.1f};

    locomotion::PolicyCommand cmd = ctrl.step(state);
    if (i >= kWarmup) {
      latencies.push_back(cmd.inference_time_us);
    }
  }

  std::sort(latencies.begin(), latencies.end());
  const double sum = std::accumulate(latencies.begin(), latencies.end(), 0.0);
  const double mean_us = sum / static_cast<double>(latencies.size());
  const double p50_us = latencies[latencies.size() * 50 / 100];
  const double p95_us = latencies[latencies.size() * 95 / 100];
  const double p99_us = latencies[latencies.size() * 99 / 100];
  const double max_us = latencies.back();

  std::cout << std::fixed << std::setprecision(2);
  std::cout << "=== 500 Hz C++ Neural Locomotion Controller Benchmark (10,000 ticks) ===\n";
  std::cout << "500 Hz Period Budget : 2000.00 us\n";
  std::cout << "Mean Latency         : " << mean_us << " us\n";
  std::cout << "p50  Latency         : " << p50_us << " us\n";
  std::cout << "p95  Latency         : " << p95_us << " us\n";
  std::cout << "p99  Latency         : " << p99_us << " us\n";
  std::cout << "Max  Latency         : " << max_us << " us\n";
  std::cout << "Real-Time Headroom   : " << (2000.0 / std::max(1e-6, p99_us)) << "x\n";

  return (p99_us < 2000.0) ? 0 : 1;
}
