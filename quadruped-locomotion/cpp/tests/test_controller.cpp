#include <cmath>
#include <cstdlib>
#include <iostream>

#include "locomotion/controller.hpp"
#include "locomotion/hil_thermal_guard.hpp"
#include "locomotion/terrain_estimator.hpp"

using namespace locomotion;

#define CHECK(cond)                                                          \
  do {                                                                       \
    if (!(cond)) {                                                           \
      std::cerr << "CHECK FAILED at " << __FILE__ << ":" << __LINE__ << ": " \
                << #cond << "\n";                                            \
      std::exit(1);                                                          \
    }                                                                        \
  } while (0)

static void test_kinematics_and_grf() {
  RobotState state{};
  state.q = DEFAULT_JOINT_POS;
  // Simulate 40 N upward GRF on each foot -> tau = -J^T * [0, 0, 40]
  // At q=[0, 0.75, -1.50], dpz/dq1 = +0.21*sin(0.75) + 0.21*sin(-0.75) = 0 -> tau_thigh = 0
  // dpz/dq2 = +0.21*sin(-0.75) = -0.143144 -> tau_knee = -(-0.143144)*40 = +5.7257 Nm
  for (int leg = 0; leg < NUM_LEGS; ++leg) {
    state.tau_meas[leg * 3 + 0] = 0.0f;
    state.tau_meas[leg * 3 + 1] = 0.0f;
    state.tau_meas[leg * 3 + 2] = 5.7257f;
  }
  // Put RL leg in swing (zero torque)
  state.tau_meas[3 * 3 + 2] = 0.0f;

  TerrainEstimate est{};
  BlindTerrainEstimator::compute_kinematics_and_forces(state, est);

  // FR foot should sit at x = 0.19, y = -0.137, z = -0.3073
  CHECK(std::abs(est.foot_pos_body[0] - 0.190f) < 1e-3f);
  CHECK(std::abs(est.foot_pos_body[1] - (-0.137f)) < 1e-3f);
  CHECK(std::abs(est.foot_pos_body[2] - (-0.3073f)) < 1e-3f);

  // FR vertical GRF should recover ~40 N and high contact probability
  CHECK(std::abs(est.foot_force_est[2] - 40.0f) < 1.5f);
  CHECK(est.contact_prob[0] > 0.99f);

  // RL swing leg has near-zero GRF and low contact probability
  CHECK(std::abs(est.foot_force_est[3 * 3 + 2]) < 1.0f);
  CHECK(est.contact_prob[3] < 0.06f);
  std::cout << "[PASS] test_kinematics_and_grf\n";
}

static void test_hil_torque_rate_and_thermal_protection() {
  ThermalConfig cfg;
  cfg.ambient_temp_c = 25.0f;
  cfg.soft_limit_c = 95.0f;
  cfg.hard_limit_c = 120.0f;
  cfg.torque_rate_limit_nms = 650.0f;  // 1.3 Nm max change per 2 ms tick
  HilThermalGuard guard(cfg);

  std::array<float, NUM_JOINTS> tau_raw{};
  tau_raw.fill(35.0f);  // Huge instantaneous step demand
  std::array<float, NUM_JOINTS> dq{};
  std::array<float, NUM_JOINTS> tau_out{};
  ThermalDiagnostics diag{};

  // Tick 1: torque rate limiter must clamp 0 -> <= 1.3 Nm
  guard.filter_and_step(tau_raw, dq, CONTROL_DT, tau_out, diag);
  CHECK(diag.rate_clamped[1]);
  CHECK(tau_out[1] <= 1.3001f);
  CHECK(tau_out[1] >= 1.2999f);

  // Simulate heavy sustained stall torque until thermal derating triggers
  bool saw_soft_derate = false;
  bool saw_hard_fault = false;
  for (int step = 0; step < 30000; ++step) {
    guard.filter_and_step(tau_raw, dq, CONTROL_DT, tau_out, diag);
    if (diag.winding_temp_c[2] > 96.0f && diag.derate_scale[2] < 0.99f) {
      saw_soft_derate = true;
    }
    if (diag.emergency_fault) {
      saw_hard_fault = true;
      // Allow a few ticks for the rate-limiter to ramp joint 2 safely to <= 2 Nm
      for (int k = 0; k < 20; ++k) {
        guard.filter_and_step(tau_raw, dq, CONTROL_DT, tau_out, diag);
      }
      break;
    }
  }
  CHECK(saw_soft_derate);
  CHECK(saw_hard_fault);
  // Under hard fault on knee (joint 2), output ramps down safely to passive damping (<= 2 Nm)
  CHECK(std::abs(tau_out[2]) <= 2.01f);
  std::cout << "[PASS] test_hil_torque_rate_and_thermal_protection\n";
}

static void test_controller_500hz_pipeline() {
  ControllerConfig cfg;
  cfg.policy_decimation = 1;
  LocomotionController ctrl(cfg);

  RobotState state{};
  state.projected_gravity = {0.0f, 0.0f, -1.0f};
  state.base_lin_acc = {0.0f, 0.0f, 9.81f};
  state.q = DEFAULT_JOINT_POS;
  state.vel_cmd = {0.5f, 0.0f, 0.0f};

  for (int i = 0; i < 100; ++i) {
    PolicyCommand cmd = ctrl.step(state);
    for (int j = 0; j < NUM_JOINTS; ++j) {
      CHECK(std::isfinite(cmd.tau_cmd[j]));
      CHECK(std::isfinite(cmd.action[j]));
    }
    CHECK(cmd.inference_time_us < 2000.0);
  }
  CHECK(ctrl.tick_count() == 100);
  std::cout << "[PASS] test_controller_500hz_pipeline\n";
}

int main() {
  test_kinematics_and_grf();
  test_hil_torque_rate_and_thermal_protection();
  test_controller_500hz_pipeline();
  std::cout << "All C++ 500 Hz controller unit tests passed!\n";
  return 0;
}
