#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

#include <Eigen/Dense>
#include <Eigen/Geometry>

namespace tactile_rt {

inline constexpr size_t kNumTactileTaxels = 16;
inline constexpr size_t kBaseObsDim = 36;  // 34 sensor/proprio + 2 controller nominal spiral offset
inline constexpr size_t kFtDerivHistorySteps = 5;  // 5 steps @ 100 Hz (50 ms window)
inline constexpr size_t kFtDerivDim = 6;           // [dFx, dFy, dFz, dTx, dTy, dTz]
inline constexpr size_t kObsDim = kBaseObsDim + kFtDerivHistorySteps * kFtDerivDim;  // 66
inline constexpr size_t kActDim = 6;

enum class AssemblyTaskMode : int {
  kUsbcBlind = 0,
  kDdr5SnapFit = 1,
};

enum class LatchPhase : int {
  kApproach = 0,
  kPressing = 1,
  kLatchedHold = 2,
};

struct Pose6D {
  Eigen::Vector3d position = Eigen::Vector3d::Zero();
  Eigen::Quaterniond orientation = Eigen::Quaterniond::Identity();
};

struct Twist6D {
  Eigen::Vector3d linear = Eigen::Vector3d::Zero();
  Eigen::Vector3d angular = Eigen::Vector3d::Zero();
};

struct Wrench6D {
  Eigen::Vector3d force = Eigen::Vector3d::Zero();
  Eigen::Vector3d torque = Eigen::Vector3d::Zero();
};

struct TactileFrame {
  std::array<double, kNumTactileTaxels> taxels{};
};

struct SensorInput {
  Pose6D ee_pose{};
  Twist6D ee_twist{};
  Wrench6D ft_wrench{};
  TactileFrame tactile{};
  double sim_time_s{0.0};
};

struct ImpedanceGains {
  Eigen::Vector3d stiffness_trans{2800.0, 2800.0, 700.0};
  Eigen::Vector3d stiffness_rot{20.0, 20.0, 16.0};
  Eigen::Vector3d virtual_mass{1.5, 1.5, 1.5};
  Eigen::Vector3d virtual_inertia{0.04, 0.04, 0.04};
  double damping_ratio{1.0};
};

struct SafetyLimits {
  double max_force_n{60.0};
  double max_torque_nm{4.5};
  double max_wrench_rate_n_per_step{12.0};
  double max_torque_rate_nm_per_step{0.8};
  double max_residual_pos_m{0.00085};
  double max_residual_rot_rad{0.025};
  double max_step_pos_m{0.00018};
  double max_step_rot_rad{0.008};
  double energy_tank_max_j{2.0};
};

struct ResidualAction {
  Eigen::Vector3d delta_pos = Eigen::Vector3d::Zero();
  Eigen::Vector3d delta_rot = Eigen::Vector3d::Zero();
};

struct ControllerOutput {
  Wrench6D command_wrench{};
  Pose6D target_pose{};
  ResidualAction clamped_residual{};
  double energy_tank_j{0.0};
  bool safety_clamped{false};
  bool latch_detected{false};
  LatchPhase latch_phase{LatchPhase::kApproach};
};

using ObservationArray = std::array<double, kObsDim>;
using ActionArray = std::array<double, kActDim>;

}  // namespace tactile_rt
