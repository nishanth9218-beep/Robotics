#include "tactile_rt/impedance_controller.hpp"

#include <algorithm>
#include <cmath>

namespace tactile_rt {

namespace {

Eigen::Vector3d ClampVectorNorm(const Eigen::Vector3d& v, double max_norm, bool& clamped) noexcept {
  const double n = v.norm();
  if (n > max_norm && n > 1e-12) {
    clamped = true;
    return v * (max_norm / n);
  }
  return v;
}

Eigen::Vector3d ClampRate(const Eigen::Vector3d& target,
                          const Eigen::Vector3d& prev,
                          double max_delta,
                          bool& clamped) noexcept {
  const Eigen::Vector3d diff = target - prev;
  const double n = diff.norm();
  if (n > max_delta && n > 1e-12) {
    clamped = true;
    return prev + diff * (max_delta / n);
  }
  return target;
}

}  // namespace

CartesianImpedanceController::CartesianImpedanceController(
    const ImpedanceGains& gains,
    const SafetyLimits& limits)
    : gains_(gains), limits_(limits) {
  UpdateDamping();
  energy_tank_j_ = 0.5 * limits_.energy_tank_max_j;
}

void CartesianImpedanceController::Reset(double dt_s) noexcept {
  dt_s_ = std::max(dt_s, 1e-5);
  prev_residual_ = ResidualAction{};
  prev_wrench_ = Wrench6D{};
  has_prev_wrench_ = false;
  energy_tank_j_ = 0.5 * limits_.energy_tank_max_j;
}

void CartesianImpedanceController::SetGains(const ImpedanceGains& gains) noexcept {
  gains_ = gains;
  UpdateDamping();
}

void CartesianImpedanceController::SetLimits(const SafetyLimits& limits) noexcept {
  limits_ = limits;
  energy_tank_j_ = std::min(energy_tank_j_, limits_.energy_tank_max_j);
}

void CartesianImpedanceController::UpdateDamping() noexcept {
  const double two_zeta = 2.0 * std::max(gains_.damping_ratio, 0.1);
  for (int i = 0; i < 3; ++i) {
    damping_trans_[i] = two_zeta * std::sqrt(std::max(0.0, gains_.stiffness_trans[i] * gains_.virtual_mass[i]));
    damping_rot_[i] = two_zeta * std::sqrt(std::max(0.0, gains_.stiffness_rot[i] * gains_.virtual_inertia[i]));
  }
}

Eigen::Vector3d CartesianImpedanceController::ComputeOrientationError(
    const Eigen::Quaterniond& desired,
    const Eigen::Quaterniond& current) noexcept {
  Eigen::Quaterniond q_des = desired.normalized();
  Eigen::Quaterniond q_cur = current.normalized();
  Eigen::Quaterniond q_err = q_des * q_cur.conjugate();
  if (q_err.w() < 0.0) {
    q_err.coeffs() = -q_err.coeffs();
  }
  const Eigen::Vector3d v(q_err.x(), q_err.y(), q_err.z());
  const double v_norm = v.norm();
  if (v_norm < 1e-9) {
    return 2.0 * v;
  }
  const double w_clamped = std::clamp(q_err.w(), -1.0, 1.0);
  const double angle = 2.0 * std::atan2(v_norm, w_clamped);
  return (angle / v_norm) * v;
}

Eigen::Quaterniond CartesianImpedanceController::ApplyAxisAngleOffset(
    const Eigen::Quaterniond& base,
    const Eigen::Vector3d& axis_angle) noexcept {
  const double theta = axis_angle.norm();
  if (theta < 1e-10) {
    return base.normalized();
  }
  const Eigen::AngleAxisd aa(theta, axis_angle / theta);
  return (Eigen::Quaterniond(aa) * base).normalized();
}

ControllerOutput CartesianImpedanceController::Compute(
    const Pose6D& current_pose,
    const Twist6D& current_twist,
    const Pose6D& nominal_target,
    const Wrench6D& feedforward_wrench,
    const ResidualAction& residual_action) noexcept {
  ControllerOutput out{};
  bool clamped = false;

  // 1. Clamp residual action magnitude and per-cycle slew rate.
  ResidualAction res = residual_action;
  res.delta_pos = ClampVectorNorm(res.delta_pos, limits_.max_residual_pos_m, clamped);
  res.delta_rot = ClampVectorNorm(res.delta_rot, limits_.max_residual_rot_rad, clamped);

  res.delta_pos = ClampRate(res.delta_pos, prev_residual_.delta_pos, limits_.max_step_pos_m, clamped);
  res.delta_rot = ClampRate(res.delta_rot, prev_residual_.delta_rot, limits_.max_step_rot_rad, clamped);

  // 2. Passivity energy-tank scaling on residual force injection.
  const Eigen::Vector3d res_force = gains_.stiffness_trans.cwiseProduct(res.delta_pos);
  const Eigen::Vector3d res_torque = gains_.stiffness_rot.cwiseProduct(res.delta_rot);
  const double residual_power =
      res_force.dot(current_twist.linear) + res_torque.dot(current_twist.angular);

  // Natural damping dissipation replenishes the tank; active residual injection drains it.
  const double damping_power =
      damping_trans_.cwiseProduct(current_twist.linear).dot(current_twist.linear) +
      damping_rot_.cwiseProduct(current_twist.angular).dot(current_twist.angular);

  double tank_scale = 1.0;
  if (residual_power > 0.0 && energy_tank_j_ <= 1e-6) {
    tank_scale = 0.0;
    clamped = true;
  } else if (residual_power > 0.0) {
    const double needed_j = residual_power * dt_s_;
    if (needed_j > energy_tank_j_) {
      tank_scale = std::clamp(energy_tank_j_ / needed_j, 0.0, 1.0);
      clamped = true;
    }
  }

  res.delta_pos *= tank_scale;
  res.delta_rot *= tank_scale;
  const double net_power_in = damping_power - tank_scale * residual_power;
  energy_tank_j_ = std::clamp(energy_tank_j_ + net_power_in * dt_s_, 0.0, limits_.energy_tank_max_j);

  prev_residual_ = res;

  // 3. Form combined target pose = nominal + clamped residual.
  Pose6D target_pose;
  target_pose.position = nominal_target.position + res.delta_pos;
  target_pose.orientation = ApplyAxisAngleOffset(nominal_target.orientation, res.delta_rot);

  // 4. SE(3) impedance control law.
  const Eigen::Vector3d pos_err = target_pose.position - current_pose.position;
  const Eigen::Vector3d rot_err = ComputeOrientationError(target_pose.orientation, current_pose.orientation);

  Eigen::Vector3d cmd_force =
      gains_.stiffness_trans.cwiseProduct(pos_err) -
      damping_trans_.cwiseProduct(current_twist.linear) +
      feedforward_wrench.force;

  Eigen::Vector3d cmd_torque =
      gains_.stiffness_rot.cwiseProduct(rot_err) -
      damping_rot_.cwiseProduct(current_twist.angular) +
      feedforward_wrench.torque;

  // 5. Enforce hard safety force/torque bounds & step slew-rate limits.
  cmd_force = ClampVectorNorm(cmd_force, limits_.max_force_n, clamped);
  cmd_torque = ClampVectorNorm(cmd_torque, limits_.max_torque_nm, clamped);

  if (has_prev_wrench_) {
    cmd_force = ClampRate(cmd_force, prev_wrench_.force, limits_.max_wrench_rate_n_per_step, clamped);
    cmd_torque = ClampRate(cmd_torque, prev_wrench_.torque, limits_.max_torque_rate_nm_per_step, clamped);
  }

  prev_wrench_.force = cmd_force;
  prev_wrench_.torque = cmd_torque;
  has_prev_wrench_ = true;

  out.command_wrench.force = cmd_force;
  out.command_wrench.torque = cmd_torque;
  out.target_pose = target_pose;
  out.clamped_residual = res;
  out.energy_tank_j = energy_tank_j_;
  out.safety_clamped = clamped;
  return out;
}

}  // namespace tactile_rt
