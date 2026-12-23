#include <cmath>
#include <iostream>
#include <memory>
#include <vector>

#include "test_common.hpp"

#include "vio/backend/factors.hpp"
#include "vio/backend/marginalization.hpp"

namespace {

void checkVisualFactorJacobians() {
  Eigen::Matrix3d R_bc;
  R_bc << 0, 0, 1, -1, 0, 0, 0, -1, 0;
  const Eigen::Vector3d t_bc(0.05, -0.02, 0.03);
  const Eigen::Matrix2d sqrt_info = 300.0 * Eigen::Matrix2d::Identity();

  const Eigen::Vector2d pts_i(0.12, -0.08);
  const Eigen::Vector2d pts_j(0.22, -0.03);
  vio::backend::VisualReprojectionFactor factor(pts_i, pts_j, R_bc, t_bc, sqrt_info);
  vio::backend::PoseManifold manifold;

  std::array<double, 7> pose_i{0.2, -0.1, 1.3, 0.05, -0.04, 0.12, 0.99};
  std::array<double, 7> pose_j{0.6, 0.15, 1.45, -0.06, 0.08, 0.25, 0.96};
  Eigen::Map<Eigen::Quaterniond>(pose_i.data() + 3).normalize();
  Eigen::Map<Eigen::Quaterniond>(pose_j.data() + 3).normalize();
  double inv_depth = 0.25;

  const double* params[3] = {pose_i.data(), pose_j.data(), &inv_depth};
  Eigen::Vector2d r0;
  Eigen::Matrix<double, 2, 7, Eigen::RowMajor> J0_amb, J1_amb;
  Eigen::Vector2d J2;
  double* jacs[3] = {J0_amb.data(), J1_amb.data(), J2.data()};
  factor.Evaluate(params, r0.data(), jacs);

  Eigen::Matrix<double, 2, 6, Eigen::RowMajor> J0_tan, J1_tan;
  manifold.RightMultiplyByPlusJacobian(pose_i.data(), 2, J0_amb.data(), J0_tan.data());
  manifold.RightMultiplyByPlusJacobian(pose_j.data(), 2, J1_amb.data(), J1_tan.data());

  constexpr double eps = 1e-6;
  for (int k = 0; k < 6; ++k) {
    double delta[6]{};
    delta[k] = eps;
    std::array<double, 7> p_plus{}, p_minus{};
    manifold.Plus(pose_i.data(), delta, p_plus.data());
    delta[k] = -eps;
    manifold.Plus(pose_i.data(), delta, p_minus.data());

    const double* pp[3] = {p_plus.data(), pose_j.data(), &inv_depth};
    const double* pm[3] = {p_minus.data(), pose_j.data(), &inv_depth};
    Eigen::Vector2d rp, rm;
    factor.Evaluate(pp, rp.data(), nullptr);
    factor.Evaluate(pm, rm.data(), nullptr);
    const Eigen::Vector2d fd = (rp - rm) / (2.0 * eps);
    VIO_CHECK((fd - J0_tan.col(k)).norm() < 1e-4);
  }

  for (int k = 0; k < 6; ++k) {
    double delta[6]{};
    delta[k] = eps;
    std::array<double, 7> p_plus{}, p_minus{};
    manifold.Plus(pose_j.data(), delta, p_plus.data());
    delta[k] = -eps;
    manifold.Plus(pose_j.data(), delta, p_minus.data());

    const double* pp[3] = {pose_i.data(), p_plus.data(), &inv_depth};
    const double* pm[3] = {pose_i.data(), p_minus.data(), &inv_depth};
    Eigen::Vector2d rp, rm;
    factor.Evaluate(pp, rp.data(), nullptr);
    factor.Evaluate(pm, rm.data(), nullptr);
    const Eigen::Vector2d fd = (rp - rm) / (2.0 * eps);
    VIO_CHECK((fd - J1_tan.col(k)).norm() < 1e-4);
  }

  {
    double inv_p = inv_depth + eps, inv_m = inv_depth - eps;
    const double* pp[3] = {pose_i.data(), pose_j.data(), &inv_p};
    const double* pm[3] = {pose_i.data(), pose_j.data(), &inv_m};
    Eigen::Vector2d rp, rm;
    factor.Evaluate(pp, rp.data(), nullptr);
    factor.Evaluate(pm, rm.data(), nullptr);
    const Eigen::Vector2d fd = (rp - rm) / (2.0 * eps);
    VIO_CHECK((fd - J2).norm() < 1e-4);
  }
}

void checkImuFactorJacobians() {
  vio::ImuNoiseParams noise;
  const Eigen::Vector3d ba_lin(0.02, -0.01, 0.03);
  const Eigen::Vector3d bg_lin(-0.005, 0.008, -0.004);
  vio::ImuPreintegrator preint(noise, ba_lin, bg_lin);
  for (int i = 0; i <= 20; ++i) {
    vio::ImuSample s;
    s.timestamp_sec = i * 0.005;
    s.accel = {0.5, -0.4, 9.9};
    s.gyro = {0.2, -0.15, 0.3};
    preint.pushSample(s);
  }

  const Eigen::Vector3d g(0.0, 0.0, -9.81);
  vio::backend::ImuPreintegrationFactor factor(preint, g);
  vio::backend::PoseManifold manifold;

  std::array<double, 7> pose_i{0.1, 0.2, 1.0, 0.04, -0.05, 0.1, 0.99};
  Eigen::Map<Eigen::Quaterniond>(pose_i.data() + 3).normalize();
  std::array<double, 9> sb_i{0.5, -0.2, 0.1, 0.03, -0.02, 0.04, -0.002, 0.01, -0.001};

  std::array<double, 7> pose_j{0.18, 0.16, 1.04, 0.07, -0.06, 0.15, 0.98};
  Eigen::Map<Eigen::Quaterniond>(pose_j.data() + 3).normalize();
  std::array<double, 9> sb_j{0.55, -0.25, 0.12, 0.031, -0.019, 0.039, -0.002, 0.011, -0.001};

  const double* params[4] = {pose_i.data(), sb_i.data(), pose_j.data(), sb_j.data()};
  Eigen::Matrix<double, 15, 1> r0;
  Eigen::Matrix<double, 15, 7, Eigen::RowMajor> J0_amb, J2_amb;
  Eigen::Matrix<double, 15, 9, Eigen::RowMajor> J1, J3;
  double* jacs[4] = {J0_amb.data(), J1.data(), J2_amb.data(), J3.data()};
  factor.Evaluate(params, r0.data(), jacs);

  Eigen::Matrix<double, 15, 6, Eigen::RowMajor> J0_tan, J2_tan;
  manifold.RightMultiplyByPlusJacobian(pose_i.data(), 15, J0_amb.data(), J0_tan.data());
  manifold.RightMultiplyByPlusJacobian(pose_j.data(), 15, J2_amb.data(), J2_tan.data());

  constexpr double eps = 1e-6;
  for (int k = 0; k < 6; ++k) {
    double delta[6]{};
    delta[k] = eps;
    std::array<double, 7> pp{}, pm{};
    manifold.Plus(pose_i.data(), delta, pp.data());
    delta[k] = -eps;
    manifold.Plus(pose_i.data(), delta, pm.data());

    const double* p_plus[4] = {pp.data(), sb_i.data(), pose_j.data(), sb_j.data()};
    const double* p_minus[4] = {pm.data(), sb_i.data(), pose_j.data(), sb_j.data()};
    Eigen::Matrix<double, 15, 1> rp, rm;
    factor.Evaluate(p_plus, rp.data(), nullptr);
    factor.Evaluate(p_minus, rm.data(), nullptr);
    const Eigen::Matrix<double, 15, 1> fd = (rp - rm) / (2.0 * eps);
    VIO_CHECK((fd - J0_tan.col(k)).norm() < 1e-3);
  }

  for (int k = 0; k < 9; ++k) {
    auto sbp = sb_i, sbm = sb_i;
    sbp[k] += eps;
    sbm[k] -= eps;
    const double* p_plus[4] = {pose_i.data(), sbp.data(), pose_j.data(), sb_j.data()};
    const double* p_minus[4] = {pose_i.data(), sbm.data(), pose_j.data(), sb_j.data()};
    Eigen::Matrix<double, 15, 1> rp, rm;
    factor.Evaluate(p_plus, rp.data(), nullptr);
    factor.Evaluate(p_minus, rm.data(), nullptr);
    const Eigen::Matrix<double, 15, 1> fd = (rp - rm) / (2.0 * eps);
    VIO_CHECK((fd - J1.col(k)).norm() < 1e-3);
  }

  for (int k = 0; k < 6; ++k) {
    double delta[6]{};
    delta[k] = eps;
    std::array<double, 7> pp{}, pm{};
    manifold.Plus(pose_j.data(), delta, pp.data());
    delta[k] = -eps;
    manifold.Plus(pose_j.data(), delta, pm.data());

    const double* p_plus[4] = {pose_i.data(), sb_i.data(), pp.data(), sb_j.data()};
    const double* p_minus[4] = {pose_i.data(), sb_i.data(), pm.data(), sb_j.data()};
    Eigen::Matrix<double, 15, 1> rp, rm;
    factor.Evaluate(p_plus, rp.data(), nullptr);
    factor.Evaluate(p_minus, rm.data(), nullptr);
    const Eigen::Matrix<double, 15, 1> fd = (rp - rm) / (2.0 * eps);
    VIO_CHECK((fd - J2_tan.col(k)).norm() < 1e-3);
  }

  for (int k = 0; k < 9; ++k) {
    auto sbp = sb_j, sbm = sb_j;
    sbp[k] += eps;
    sbm[k] -= eps;
    const double* p_plus[4] = {pose_i.data(), sb_i.data(), pose_j.data(), sbp.data()};
    const double* p_minus[4] = {pose_i.data(), sb_i.data(), pose_j.data(), sbm.data()};
    Eigen::Matrix<double, 15, 1> rp, rm;
    factor.Evaluate(p_plus, rp.data(), nullptr);
    factor.Evaluate(p_minus, rm.data(), nullptr);
    const Eigen::Matrix<double, 15, 1> fd = (rp - rm) / (2.0 * eps);
    VIO_CHECK((fd - J3.col(k)).norm() < 1e-3);
  }
}

}  // namespace

int main() {
  checkVisualFactorJacobians();
  checkImuFactorJacobians();
  std::cout << "[PASS] test_ceres_factors (Visual & IMU analytical Jacobians verified vs FD)\n";
  return 0;
}
