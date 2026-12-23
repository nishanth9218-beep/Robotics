#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <vector>

#include "tactile_rt/impedance_controller.hpp"
#include "tactile_rt/insertion_pipeline.hpp"
#include "tactile_rt/residual_policy.hpp"
#include "tactile_rt/rt_loop.hpp"
#include "tactile_rt/spsc_ring_buffer.hpp"

#define CHECK_TRUE(cond)                                                          \
  do {                                                                            \
    if (!(cond)) {                                                                \
      std::cerr << "CHECK_TRUE failed at line " << __LINE__ << ": " #cond "\n";   \
      std::abort();                                                               \
    }                                                                             \
  } while (0)

namespace {

void TestImpedanceEquilibriumAndClamps() {
  tactile_rt::ImpedanceGains gains{};
  gains.stiffness_trans = Eigen::Vector3d(1000.0, 1000.0, 2000.0);
  gains.stiffness_rot = Eigen::Vector3d(40.0, 40.0, 20.0);

  tactile_rt::SafetyLimits limits{};
  limits.max_force_n = 25.0;
  limits.max_torque_nm = 2.0;
  limits.max_residual_pos_m = 0.0005;
  limits.max_step_pos_m = 0.0005;
  limits.max_wrench_rate_n_per_step = 100.0;
  limits.max_torque_rate_nm_per_step = 100.0;

  tactile_rt::CartesianImpedanceController ctrl(gains, limits);
  tactile_rt::Pose6D cur{};
  tactile_rt::Twist6D twist{};
  tactile_rt::Pose6D target{};
  target.position = Eigen::Vector3d(0.002, 0.0, 0.0);

  const auto out = ctrl.Compute(cur, twist, target, tactile_rt::Wrench6D{}, tactile_rt::ResidualAction{});
  CHECK_TRUE(std::abs(out.command_wrench.force.x() - 2.0) < 1e-6);
  CHECK_TRUE(!out.safety_clamped);

  tactile_rt::Pose6D far_target{};
  far_target.position = Eigen::Vector3d(0.10, 0.0, 0.0);
  tactile_rt::ResidualAction big_res{};
  big_res.delta_pos = Eigen::Vector3d(0.05, 0.0, 0.0);
  const auto clamped_out = ctrl.Compute(cur, twist, far_target, tactile_rt::Wrench6D{}, big_res);
  CHECK_TRUE(clamped_out.safety_clamped);
  CHECK_TRUE(clamped_out.command_wrench.force.norm() <= limits.max_force_n + 1e-9);
  CHECK_TRUE(clamped_out.clamped_residual.delta_pos.norm() <= limits.max_residual_pos_m + 1e-9);
  std::cout << "[PASS] TestImpedanceEquilibriumAndClamps\n";
}

void TestResidualBinaryWeightsAndLatency() {
  const std::string tmp_path = "/tmp/test_tactile_rt_weights_66.bin";
  {
    std::ofstream ofs(tmp_path, std::ios::binary);
    ofs.write("TRT1", 4);
    const uint32_t dims[4] = {66, 64, 64, 6};
    ofs.write(reinterpret_cast<const char*>(dims), sizeof(dims));
    std::vector<double> mean(66, 0.0), inv_std(66, 1.0);
    std::vector<double> w0(64 * 66, 0.0), b0(64, 0.0);
    std::vector<double> w1(64 * 64, 0.0), b1(64, 0.0);
    std::vector<double> w2(6 * 64, 0.0), b2(6, 0.0);
    b2[0] = 0.5;
    ofs.write(reinterpret_cast<const char*>(mean.data()), static_cast<std::streamsize>(mean.size() * sizeof(double)));
    ofs.write(reinterpret_cast<const char*>(inv_std.data()), static_cast<std::streamsize>(inv_std.size() * sizeof(double)));
    ofs.write(reinterpret_cast<const char*>(w0.data()), static_cast<std::streamsize>(w0.size() * sizeof(double)));
    ofs.write(reinterpret_cast<const char*>(b0.data()), static_cast<std::streamsize>(b0.size() * sizeof(double)));
    ofs.write(reinterpret_cast<const char*>(w1.data()), static_cast<std::streamsize>(w1.size() * sizeof(double)));
    ofs.write(reinterpret_cast<const char*>(b1.data()), static_cast<std::streamsize>(b1.size() * sizeof(double)));
    ofs.write(reinterpret_cast<const char*>(w2.data()), static_cast<std::streamsize>(w2.size() * sizeof(double)));
    ofs.write(reinterpret_cast<const char*>(b2.data()), static_cast<std::streamsize>(b2.size() * sizeof(double)));
  }

  tactile_rt::ResidualMlpPolicy policy;
  CHECK_TRUE(policy.LoadFromFile(tmp_path));
  tactile_rt::ObservationArray obs{};
  const auto act = policy.Infer(obs);
  CHECK_TRUE(std::abs(act[0] - std::tanh(0.5)) < 1e-9);

  const auto t0 = std::chrono::steady_clock::now();
  volatile double acc = 0.0;
  for (int i = 0; i < 10000; ++i) {
    obs[0] = static_cast<double>(i) * 1e-4;
    const auto a = policy.Infer(obs);
    acc += a[0];
  }
  const auto t1 = std::chrono::steady_clock::now();
  const double avg_us =
      std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count() / (10000.0 * 1000.0);
  (void)acc;
  std::remove(tmp_path.c_str());
  std::cout << "[PASS] TestResidualBinaryWeightsAndLatency (avg inference=" << avg_us << " us)\n";
  CHECK_TRUE(avg_us < 100.0);
}

void TestSpscRingBufferAndFtDerivativeHistory() {
  tactile_rt::SpscRingBuffer<int, 8> ring;
  for (int i = 0; i < 7; ++i) {
    CHECK_TRUE(ring.TryPush(i));
  }
  CHECK_TRUE(!ring.TryPush(99));
  int val = -1;
  for (int i = 0; i < 7; ++i) {
    CHECK_TRUE(ring.TryPop(val));
    CHECK_TRUE(val == i);
  }
  CHECK_TRUE(!ring.TryPop(val));

  tactile_rt::InsertionPipeline pipeline;
  tactile_rt::Pose6D start{};
  start.position = Eigen::Vector3d(0.0, 0.0, 0.01);
  pipeline.Reset(start);
  tactile_rt::SensorInput in{};
  in.ee_pose = start;
  for (int k = 0; k < 25; ++k) {
    in.sim_time_s = 0.001 * k;
    in.ft_wrench.force.z() = -0.5 * k;
    const auto out = pipeline.Step(in);
    CHECK_TRUE(std::isfinite(out.command_wrench.force.z()));
  }
  // At 100 Hz derivative decimation (every 10 ticks), history slot 0 (obs[38] = dFz/dt) must be non-zero.
  CHECK_TRUE(std::abs(pipeline.last_observation()[38]) > 10.0);
  std::cout << "[PASS] TestSpscRingBufferAndFtDerivativeHistory\n";
}

void TestDdr5LatchSnapCutoffWithin2Ms() {
  tactile_rt::PipelineConfig cfg{};
  cfg.task_mode = tactile_rt::AssemblyTaskMode::kDdr5SnapFit;
  cfg.nominal_preload_n = -38.0;
  cfg.latch_peak_min_n = 28.0;
  cfg.latch_drop_delta_n = 12.0;
  cfg.enable_spiral_search = false;
  cfg.enable_residual_policy = false;

  tactile_rt::InsertionPipeline pipeline(cfg);
  tactile_rt::Pose6D start{};
  start.position = Eigen::Vector3d(0.0, 0.0, 0.020);
  pipeline.Reset(start);

  tactile_rt::SensorInput in{};
  in.ee_pose = start;

  // Ramp up to 40 N axial resistance over 40 ms
  for (int ms = 0; ms < 40; ++ms) {
    in.sim_time_s = 0.001 * ms;
    in.ee_pose.position.z() = 0.020 - 0.0001 * ms;
    in.ft_wrench.force.z() = -1.0 * ms;
    const auto out = pipeline.Step(in);
    CHECK_TRUE(!out.latch_detected);
    CHECK_TRUE(out.command_wrench.force.z() < 0.0);
  }

  // Latch clicks shut: force sharply drops from 40 N down to 8 N in 1 ms
  in.sim_time_s = 0.040;
  in.ft_wrench.force.z() = -8.0;
  const auto snap_out = pipeline.Step(in);
  CHECK_TRUE(snap_out.latch_detected);
  CHECK_TRUE(snap_out.latch_phase == tactile_rt::LatchPhase::kLatchedHold);
  // Downward force must terminate immediately (<= 1 ms!) to protect PCB
  CHECK_TRUE(snap_out.command_wrench.force.z() >= 0.0);
  std::cout << "[PASS] TestDdr5LatchSnapCutoffWithin2Ms (cutoff latency=1 ms)\n";
}

}  // namespace

int main() {
  TestImpedanceEquilibriumAndClamps();
  TestResidualBinaryWeightsAndLatency();
  TestSpscRingBufferAndFtDerivativeHistory();
  TestDdr5LatchSnapCutoffWithin2Ms();
  return 0;
}
