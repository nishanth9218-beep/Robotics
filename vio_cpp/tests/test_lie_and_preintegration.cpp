#include <cmath>
#include <Eigen/Eigenvalues>
#include <iostream>
#include <vector>

#include "test_common.hpp"
#include "vio/imu/preintegrator.hpp"
#include "vio/math/lie_groups.hpp"

int main() {
  // 1. SO(3) Exp / Log round-trip and Right Jacobian consistency
  const Eigen::Vector3d phi(0.25, -0.41, 0.33);
  const Eigen::Matrix3d R = vio::math::expSO3(phi);
  const Eigen::Vector3d phi_back = vio::math::logSO3(R);
  VIO_CHECK((phi - phi_back).norm() < 1e-10);

  const Eigen::Matrix3d Jr = vio::math::rightJacobianSO3(phi);
  const Eigen::Matrix3d Jr_inv = vio::math::rightJacobianInvSO3(phi);
  VIO_CHECK((Jr * Jr_inv - Eigen::Matrix3d::Identity()).norm() < 1e-10);

  // Verify Exp(phi + dphi) \approx Exp(phi) * Exp(Jr(phi) * dphi)
  const Eigen::Vector3d dphi(1e-6, -2.0e-6, 1.5e-6);
  const Eigen::Matrix3d R_pert = vio::math::expSO3(phi + dphi);
  const Eigen::Matrix3d R_approx = R * vio::math::expSO3(Jr * dphi);
  VIO_CHECK((R_pert - R_approx).norm() < 1e-11);

  // 2. IMU Preintegration bias Jacobians via central finite differences
  vio::ImuNoiseParams noise;
  const Eigen::Vector3d ba0(0.05, -0.03, 0.02);
  const Eigen::Vector3d bg0(-0.01, 0.015, -0.008);

  std::vector<vio::ImuSample> samples;
  for (int i = 0; i <= 40; ++i) {
    const double t = i * 0.005;
    vio::ImuSample s;
    s.timestamp_sec = t;
    s.accel = {0.8 * std::sin(2.0 * t), -0.5 * std::cos(1.5 * t), 9.81 + 0.3 * std::sin(t)};
    s.gyro = {0.3 * std::cos(t), -0.25 * std::sin(2.0 * t), 0.4};
    samples.push_back(s);
  }

  vio::ImuPreintegrator preint(noise, ba0, bg0);
  preint.integrateSamples(samples);
  VIO_CHECK(std::abs(preint.deltaT() - 0.2) < 1e-9);

  // Verify covariance symmetry and positive-definiteness
  const auto& P = preint.covariance();
  VIO_CHECK((P - P.transpose()).norm() < 1e-12);
  Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double, 15, 15>> es(P);
  VIO_CHECK(es.eigenvalues().minCoeff() > 0.0);

  constexpr double eps = 1e-5;
  Eigen::Matrix3d num_dp_dba, num_dv_dba;
  Eigen::Matrix3d num_dp_dbg, num_dv_dbg, num_dq_dbg;

  for (int k = 0; k < 3; ++k) {
    Eigen::Vector3d d = Eigen::Vector3d::Zero();
    d(k) = eps;

    vio::ImuPreintegrator p_plus(noise, ba0 + d, bg0);
    vio::ImuPreintegrator p_minus(noise, ba0 - d, bg0);
    p_plus.integrateSamples(samples);
    p_minus.integrateSamples(samples);
    num_dp_dba.col(k) = (p_plus.deltaP() - p_minus.deltaP()) / (2.0 * eps);
    num_dv_dba.col(k) = (p_plus.deltaV() - p_minus.deltaV()) / (2.0 * eps);

    vio::ImuPreintegrator g_plus(noise, ba0, bg0 + d);
    vio::ImuPreintegrator g_minus(noise, ba0, bg0 - d);
    g_plus.integrateSamples(samples);
    g_minus.integrateSamples(samples);
    num_dp_dbg.col(k) = (g_plus.deltaP() - g_minus.deltaP()) / (2.0 * eps);
    num_dv_dbg.col(k) = (g_plus.deltaV() - g_minus.deltaV()) / (2.0 * eps);

    const Eigen::Quaterniond dq = (g_minus.deltaQ().conjugate() * g_plus.deltaQ()).normalized();
    num_dq_dbg.col(k) = vio::math::logSO3(dq) / (2.0 * eps);
  }

  VIO_CHECK((preint.dpDba() - num_dp_dba).norm() < 1e-5);
  VIO_CHECK((preint.dvDba() - num_dv_dba).norm() < 1e-5);
  VIO_CHECK((preint.dpDbg() - num_dp_dbg).norm() < 1e-5);
  VIO_CHECK((preint.dvDbg() - num_dv_dbg).norm() < 1e-5);
  VIO_CHECK((preint.dqDbg() - num_dq_dbg).norm() < 1e-5);

  std::cout << "[PASS] test_lie_and_preintegration (SO3 & IMU bias Jacobians match FD < 1e-5)\n";
  return 0;
}
