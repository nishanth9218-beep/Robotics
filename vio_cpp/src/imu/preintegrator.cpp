#include "vio/imu/preintegrator.hpp"

#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>
#include <algorithm>
#include <cmath>

#include "vio/math/lie_groups.hpp"

namespace vio {

ImuPreintegrator::ImuPreintegrator(const ImuNoiseParams& noise,
                                   const Eigen::Vector3d& init_ba,
                                   const Eigen::Vector3d& init_bg)
    : noise_(noise), linearized_ba_(init_ba), linearized_bg_(init_bg) {
  noise_cov_.setZero();
  const double na2 = noise_.accel_noise_density * noise_.accel_noise_density;
  const double ng2 = noise_.gyro_noise_density * noise_.gyro_noise_density;
  const double nba2 = noise_.accel_random_walk * noise_.accel_random_walk;
  const double nbg2 = noise_.gyro_random_walk * noise_.gyro_random_walk;

  noise_cov_.block<3, 3>(0, 0) = na2 * Eigen::Matrix3d::Identity();
  noise_cov_.block<3, 3>(3, 3) = ng2 * Eigen::Matrix3d::Identity();
  noise_cov_.block<3, 3>(6, 6) = na2 * Eigen::Matrix3d::Identity();
  noise_cov_.block<3, 3>(9, 9) = ng2 * Eigen::Matrix3d::Identity();
  noise_cov_.block<3, 3>(12, 12) = nba2 * Eigen::Matrix3d::Identity();
  noise_cov_.block<3, 3>(15, 15) = nbg2 * Eigen::Matrix3d::Identity();
  reset(init_ba, init_bg);
}

void ImuPreintegrator::reset(const Eigen::Vector3d& init_ba, const Eigen::Vector3d& init_bg) {
  linearized_ba_ = init_ba;
  linearized_bg_ = init_bg;
  sum_dt_ = 0.0;
  delta_p_.setZero();
  delta_v_.setZero();
  delta_q_.setIdentity();
  dp_dba_.setZero();
  dp_dbg_.setZero();
  dv_dba_.setZero();
  dv_dbg_.setZero();
  dq_dbg_.setZero();
  cov_.setZero();
  samples_.clear();
}

void ImuPreintegrator::pushSample(const ImuSample& sample) {
  if (!samples_.empty()) {
    const double dt = sample.timestamp_sec - samples_.back().timestamp_sec;
    if (dt > 1e-7 && dt < 0.5) {
      midpointStep(samples_.back(), sample, dt);
    }
  }
  samples_.push_back(sample);
}

void ImuPreintegrator::integrateSamples(const std::vector<ImuSample>& samples) {
  for (const auto& s : samples) {
    pushSample(s);
  }
}

void ImuPreintegrator::repropagate(const Eigen::Vector3d& new_ba, const Eigen::Vector3d& new_bg) {
  std::vector<ImuSample> saved = std::move(samples_);
  reset(new_ba, new_bg);
  samples_.reserve(saved.size());
  for (const auto& s : saved) {
    pushSample(s);
  }
}

void ImuPreintegrator::midpointStep(const ImuSample& s0, const ImuSample& s1, double dt) {
  const Eigen::Vector3d a0_unbiased = s0.accel - linearized_ba_;
  const Eigen::Vector3d a1_unbiased = s1.accel - linearized_ba_;
  const Eigen::Vector3d w_mid = 0.5 * ((s0.gyro - linearized_bg_) + (s1.gyro - linearized_bg_));

  const Eigen::Matrix3d R0 = delta_q_.toRotationMatrix();
  const Eigen::Vector3d dtheta = w_mid * dt;
  const Eigen::Matrix3d dR_step = math::expSO3(dtheta);
  const Eigen::Matrix3d R1 = R0 * dR_step;
  const Eigen::Matrix3d Jr = math::rightJacobianSO3(dtheta);

  const Eigen::Vector3d a_mid_world = 0.5 * (R0 * a0_unbiased + R1 * a1_unbiased);

  // Error-state transition F (15x15) and noise mapping G (15x18)
  // State order: [dp (0), dtheta (3), dv (6), dba (9), dbg (12)]
  // Noise order: [na0 (0), ng0 (3), na1 (6), ng1 (9), nba (12), nbg (15)]
  Eigen::Matrix<double, 15, 15> F = Eigen::Matrix<double, 15, 15>::Identity();
  Eigen::Matrix<double, 15, 18> G = Eigen::Matrix<double, 15, 18>::Zero();

  const Eigen::Matrix3d R0_a0x = R0 * math::skew(a0_unbiased);
  const Eigen::Matrix3d R1_a1x = R1 * math::skew(a1_unbiased);
  const Eigen::Matrix3d dR_T = dR_step.transpose();
  const Eigen::Matrix3d R1_a1x_dRT = R1_a1x * dR_T;
  const Eigen::Matrix3d R1_a1x_Jr_dt = R1_a1x * Jr * dt;

  // dtheta_{k+1} = dR_step^T * dtheta_k - Jr*dt * dbg - 0.5*Jr*dt*(ng0 + ng1)
  F.block<3, 3>(3, 3) = dR_T;
  F.block<3, 3>(3, 12) = -Jr * dt;

  G.block<3, 3>(3, 3) = -0.5 * Jr * dt;
  G.block<3, 3>(3, 9) = -0.5 * Jr * dt;

  // dv_{k+1}
  const Eigen::Matrix3d dv_dtheta = -0.5 * dt * (R0_a0x + R1_a1x_dRT);
  const Eigen::Matrix3d dv_dba = -0.5 * dt * (R0 + R1);
  const Eigen::Matrix3d dv_dbg = 0.5 * dt * R1_a1x_Jr_dt;

  F.block<3, 3>(6, 3) = dv_dtheta;
  F.block<3, 3>(6, 9) = dv_dba;
  F.block<3, 3>(6, 12) = dv_dbg;

  G.block<3, 3>(6, 0) = -0.5 * dt * R0;
  G.block<3, 3>(6, 3) = 0.25 * dt * R1_a1x_Jr_dt;
  G.block<3, 3>(6, 6) = -0.5 * dt * R1;
  G.block<3, 3>(6, 9) = 0.25 * dt * R1_a1x_Jr_dt;

  // dp_{k+1}
  F.block<3, 3>(0, 6) = Eigen::Matrix3d::Identity() * dt;
  F.block<3, 3>(0, 3) = 0.5 * dt * dv_dtheta;
  F.block<3, 3>(0, 9) = 0.5 * dt * dv_dba;
  F.block<3, 3>(0, 12) = 0.5 * dt * dv_dbg;

  G.block<3, 3>(0, 0) = 0.5 * dt * G.block<3, 3>(6, 0);
  G.block<3, 3>(0, 3) = 0.5 * dt * G.block<3, 3>(6, 3);
  G.block<3, 3>(0, 6) = 0.5 * dt * G.block<3, 3>(6, 6);
  G.block<3, 3>(0, 9) = 0.5 * dt * G.block<3, 3>(6, 9);

  // Bias random walk: dba_{k+1} = dba_k + nba*dt, dbg_{k+1} = dbg_k + nbg*dt
  G.block<3, 3>(9, 12) = Eigen::Matrix3d::Identity() * dt;
  G.block<3, 3>(12, 15) = Eigen::Matrix3d::Identity() * dt;

  // Note: continuous spectral noise density S_c -> discrete covariance over step dt
  // For white measurement noise (na, ng), variance per sample is sigma^2 / dt;
  // for random walk (nba, nbg), variance over dt is sigma_b^2 / dt * dt^2 = sigma_b^2 * dt.
  // Since G scales (na, ng) by dt and (nba, nbg) by dt, dividing noise_cov_ by dt yields:
  //   cov_step(na) = sigma_a^2 * dt, cov_step(nba) = sigma_ba^2 * dt.
  const double inv_dt = 1.0 / dt;
  Eigen::Matrix<double, 18, 18> discrete_noise = noise_cov_ * inv_dt;

  cov_ = F * cov_ * F.transpose() + G * discrete_noise * G.transpose();
  cov_ = 0.5 * (cov_ + cov_.transpose());

  // Propagate bias Jacobians (note: dq_dbg uses dR_step^T rotation update)
  const Eigen::Matrix3d prev_dp_dba = dp_dba_;
  const Eigen::Matrix3d prev_dp_dbg = dp_dbg_;
  const Eigen::Matrix3d prev_dv_dba = dv_dba_;
  const Eigen::Matrix3d prev_dv_dbg = dv_dbg_;
  const Eigen::Matrix3d prev_dq_dbg = dq_dbg_;

  // Wait: dv_dtheta already couples delta_theta_k into dv, and delta_theta_k = dq_dbg * dbg
  dp_dba_ = prev_dp_dba + prev_dv_dba * dt + 0.5 * dt * dv_dba;
  dp_dbg_ = prev_dp_dbg + prev_dv_dbg * dt + 0.5 * dt * (dv_dtheta * prev_dq_dbg + dv_dbg);
  dv_dba_ = prev_dv_dba + dv_dba;
  dv_dbg_ = prev_dv_dbg + dv_dtheta * prev_dq_dbg + dv_dbg;
  dq_dbg_ = dR_T * prev_dq_dbg - Jr * dt;

  // Propagate nominal preintegrated states
  delta_p_ += delta_v_ * dt + 0.5 * a_mid_world * dt * dt;
  delta_v_ += a_mid_world * dt;
  delta_q_ = Eigen::Quaterniond(R1).normalized();
  sum_dt_ += dt;
}

Eigen::Vector3d ImuPreintegrator::correctedDeltaP(const Eigen::Vector3d& ba,
                                                  const Eigen::Vector3d& bg) const noexcept {
  return delta_p_ + dp_dba_ * (ba - linearized_ba_) + dp_dbg_ * (bg - linearized_bg_);
}

Eigen::Vector3d ImuPreintegrator::correctedDeltaV(const Eigen::Vector3d& ba,
                                                  const Eigen::Vector3d& bg) const noexcept {
  return delta_v_ + dv_dba_ * (ba - linearized_ba_) + dv_dbg_ * (bg - linearized_bg_);
}

Eigen::Quaterniond ImuPreintegrator::correctedDeltaQ(const Eigen::Vector3d& bg) const noexcept {
  const Eigen::Vector3d dbg = bg - linearized_bg_;
  return (delta_q_ * math::expSO3Quat(dq_dbg_ * dbg)).normalized();
}

Eigen::Matrix<double, 15, 1> ImuPreintegrator::evaluateResidual(
    const Eigen::Vector3d& pi, const Eigen::Quaterniond& qi,
    const Eigen::Vector3d& vi, const Eigen::Vector3d& bai, const Eigen::Vector3d& bgi,
    const Eigen::Vector3d& pj, const Eigen::Quaterniond& qj,
    const Eigen::Vector3d& vj, const Eigen::Vector3d& baj, const Eigen::Vector3d& bgj,
    const Eigen::Vector3d& gravity_world) const noexcept {
  Eigen::Matrix<double, 15, 1> res;
  const Eigen::Matrix3d Ri_T = qi.normalized().toRotationMatrix().transpose();
  const double dt = sum_dt_;
  const double dt2_half = 0.5 * dt * dt;

  const Eigen::Vector3d dp_corr = correctedDeltaP(bai, bgi);
  const Eigen::Vector3d dv_corr = correctedDeltaV(bai, bgi);
  const Eigen::Quaterniond dq_corr = correctedDeltaQ(bgi);

  res.segment<3>(0) = Ri_T * (pj - pi - vi * dt - gravity_world * dt2_half) - dp_corr;

  const Eigen::Quaterniond q_err =
      (dq_corr.conjugate() * qi.normalized().conjugate() * qj.normalized()).normalized();
  res.segment<3>(3) = math::logSO3(q_err);

  res.segment<3>(6) = Ri_T * (vj - vi - gravity_world * dt) - dv_corr;
  res.segment<3>(9) = baj - bai;
  res.segment<3>(12) = bgj - bgi;
  return res;
}

Eigen::Matrix<double, 15, 15> ImuPreintegrator::sqrtInformation() const {
  Eigen::Matrix<double, 15, 15> P = cov_;
  // Regularize diagonal for numerical robustness when sum_dt_ is small
  P.diagonal().array() += 1e-12;
  Eigen::LLT<Eigen::Matrix<double, 15, 15>> llt(P.inverse());
  if (llt.info() != Eigen::Success) {
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double, 15, 15>> es(P);
    Eigen::Matrix<double, 15, 1> inv_sqrt_vals =
        es.eigenvalues().cwiseMax(1e-12).array().rsqrt();
    return inv_sqrt_vals.asDiagonal() * es.eigenvectors().transpose();
  }
  // LLT gives P^{-1} = L * L^T, so L^T * r gives r^T * P^{-1} * r = ||L^T * r||^2
  return llt.matrixU();
}

}  // namespace vio
