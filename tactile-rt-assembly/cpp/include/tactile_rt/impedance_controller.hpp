#pragma once

#include "tactile_rt/types.hpp"

namespace tactile_rt {

/// Critically damped SE(3) Cartesian impedance controller with passivity tank & wrench clamps.
/// All methods are heap-allocation-free and deterministic for 1 kHz PREEMPT_RT execution.
class CartesianImpedanceController {
 public:
  explicit CartesianImpedanceController(
      const ImpedanceGains& gains = ImpedanceGains{},
      const SafetyLimits& limits = SafetyLimits{});

  void Reset(double dt_s = 0.001) noexcept;
  void SetGains(const ImpedanceGains& gains) noexcept;
  void SetLimits(const SafetyLimits& limits) noexcept;

  [[nodiscard]] ControllerOutput Compute(
      const Pose6D& current_pose,
      const Twist6D& current_twist,
      const Pose6D& nominal_target,
      const Wrench6D& feedforward_wrench,
      const ResidualAction& residual_action) noexcept;

  /// Compute shortest-arc SO(3) log-map error: Log(R_des * R_cur^T) in world frame.
  [[nodiscard]] static Eigen::Vector3d ComputeOrientationError(
      const Eigen::Quaterniond& desired,
      const Eigen::Quaterniond& current) noexcept;

  [[nodiscard]] static Eigen::Quaterniond ApplyAxisAngleOffset(
      const Eigen::Quaterniond& base,
      const Eigen::Vector3d& axis_angle) noexcept;

  [[nodiscard]] const ImpedanceGains& gains() const noexcept { return gains_; }
  [[nodiscard]] const SafetyLimits& limits() const noexcept { return limits_; }
  [[nodiscard]] double energy_tank_j() const noexcept { return energy_tank_j_; }

 private:
  void UpdateDamping() noexcept;

  ImpedanceGains gains_;
  SafetyLimits limits_;
  Eigen::Vector3d damping_trans_{Eigen::Vector3d::Zero()};
  Eigen::Vector3d damping_rot_{Eigen::Vector3d::Zero()};
  ResidualAction prev_residual_{};
  Wrench6D prev_wrench_{};
  double dt_s_{0.001};
  double energy_tank_j_{0.75};
  bool has_prev_wrench_{false};
};

}  // namespace tactile_rt
