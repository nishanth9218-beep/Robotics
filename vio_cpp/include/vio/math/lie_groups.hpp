#pragma once

#include <algorithm>
#include <cmath>
#include <Eigen/Core>
#include <Eigen/Geometry>

namespace vio::math {

inline constexpr double kEps = 1e-10;

[[nodiscard]] inline Eigen::Matrix3d skew(const Eigen::Vector3d& v) noexcept {
  Eigen::Matrix3d m;
  m << 0.0, -v.z(), v.y(),
       v.z(), 0.0, -v.x(),
      -v.y(), v.x(), 0.0;
  return m;
}

/**
 * @brief Exponential map SO(3): so(3) -> SO(3) using Rodrigues' formula with
 *        2nd-order Taylor fallback for small angles.
 */
[[nodiscard]] inline Eigen::Matrix3d expSO3(const Eigen::Vector3d& omega) noexcept {
  const double theta2 = omega.squaredNorm();
  const Eigen::Matrix3d K = skew(omega);
  if (theta2 < kEps) {
    return Eigen::Matrix3d::Identity() + K + 0.5 * (K * K);
  }
  const double theta = std::sqrt(theta2);
  const double inv_theta = 1.0 / theta;
  const double inv_theta2 = inv_theta * inv_theta;
  return Eigen::Matrix3d::Identity() +
         (std::sin(theta) * inv_theta) * K +
         ((1.0 - std::cos(theta)) * inv_theta2) * (K * K);
}

/**
 * @brief Exponential map SO(3) returning normalized unit quaternion.
 */
[[nodiscard]] inline Eigen::Quaterniond expSO3Quat(const Eigen::Vector3d& omega) noexcept {
  const double theta2 = omega.squaredNorm();
  if (theta2 < kEps) {
    const Eigen::Vector3d half = 0.5 * omega;
    return Eigen::Quaterniond(1.0, half.x(), half.y(), half.z()).normalized();
  }
  const double theta = std::sqrt(theta2);
  const double half_theta = 0.5 * theta;
  const double s = std::sin(half_theta) / theta;
  return Eigen::Quaterniond(std::cos(half_theta), omega.x() * s, omega.y() * s, omega.z() * s);
}

/**
 * @brief Logarithm map SO(3) -> so(3).
 */
[[nodiscard]] inline Eigen::Vector3d logSO3(const Eigen::Matrix3d& R) noexcept {
  const double trace = std::clamp(R.trace(), -1.0, 3.0);
  const double cos_theta = std::clamp(0.5 * (trace - 1.0), -1.0, 1.0);
  const double theta = std::acos(cos_theta);
  if (theta < 1e-7) {
    return 0.5 * Eigen::Vector3d(R(2, 1) - R(1, 2),
                                 R(0, 2) - R(2, 0),
                                 R(1, 0) - R(0, 1));
  }
  const double factor = theta / (2.0 * std::sin(theta));
  return factor * Eigen::Vector3d(R(2, 1) - R(1, 2),
                                  R(0, 2) - R(2, 0),
                                  R(1, 0) - R(0, 1));
}

[[nodiscard]] inline Eigen::Vector3d logSO3(const Eigen::Quaterniond& q_in) noexcept {
  Eigen::Quaterniond q = q_in.normalized();
  if (q.w() < 0.0) {
    q.coeffs() = -q.coeffs();
  }
  const Eigen::Vector3d v = q.vec();
  const double v_norm = v.norm();
  if (v_norm < 1e-8) {
    return 2.0 * v;
  }
  const double theta = 2.0 * std::atan2(v_norm, q.w());
  return (theta / v_norm) * v;
}

/**
 * @brief Right Jacobian of SO(3), J_r(phi), satisfying:
 *        Exp(phi + dphi) \approx Exp(phi) * Exp(J_r(phi) * dphi)
 */
[[nodiscard]] inline Eigen::Matrix3d rightJacobianSO3(const Eigen::Vector3d& phi) noexcept {
  const double theta2 = phi.squaredNorm();
  const Eigen::Matrix3d K = skew(phi);
  if (theta2 < kEps) {
    return Eigen::Matrix3d::Identity() - 0.5 * K + (1.0 / 6.0) * (K * K);
  }
  const double theta = std::sqrt(theta2);
  const double inv_theta2 = 1.0 / theta2;
  const double inv_theta3 = inv_theta2 / theta;
  return Eigen::Matrix3d::Identity() -
         ((1.0 - std::cos(theta)) * inv_theta2) * K +
         ((theta - std::sin(theta)) * inv_theta3) * (K * K);
}

/**
 * @brief Inverse right Jacobian of SO(3), J_r^{-1}(phi), satisfying:
 *        Log(Exp(phi) * Exp(dphi)) \approx phi + J_r^{-1}(phi) * dphi
 */
[[nodiscard]] inline Eigen::Matrix3d rightJacobianInvSO3(const Eigen::Vector3d& phi) noexcept {
  const double theta2 = phi.squaredNorm();
  const Eigen::Matrix3d K = skew(phi);
  if (theta2 < kEps) {
    return Eigen::Matrix3d::Identity() + 0.5 * K + (1.0 / 12.0) * (K * K);
  }
  const double theta = std::sqrt(theta2);
  return Eigen::Matrix3d::Identity() + 0.5 * K +
         (1.0 / theta2 - (1.0 + std::cos(theta)) / (2.0 * theta * std::sin(theta))) * (K * K);
}

/**
 * @brief Left Jacobian of SO(3): J_l(phi) = J_r(-phi).
 */
[[nodiscard]] inline Eigen::Matrix3d leftJacobianSO3(const Eigen::Vector3d& phi) noexcept {
  return rightJacobianSO3(-phi);
}

/**
 * @brief Left quaternion product matrix [q]_L such that (q1 * q2).coeffs() = qLeft(q1) * q2.coeffs()
 *        Note: Eigen stores coeffs as [x, y, z, w]. We provide explicit Hamilton [w, x, y, z]
 *        and Eigen-compatible helpers where needed.
 */
[[nodiscard]] inline Eigen::Matrix3d gravityAlignedRotation(const Eigen::Vector3d& avg_accel) noexcept {
  // Align body-measured gravity vector (avg_accel points along +Z in static NED/ENU world up)
  const Eigen::Vector3d ng1 = avg_accel.normalized();
  const Eigen::Vector3d ng2{0.0, 0.0, 1.0};
  Eigen::Matrix3d R0 = Eigen::Quaterniond::FromTwoVectors(ng1, ng2).toRotationMatrix();
  // Remove yaw around world Z so initial yaw = 0
  const double yaw = std::atan2(R0(1, 0), R0(0, 0));
  const Eigen::AngleAxisd yaw_removal(-yaw, Eigen::Vector3d::UnitZ());
  return yaw_removal.toRotationMatrix() * R0;
}

}  // namespace vio::math
