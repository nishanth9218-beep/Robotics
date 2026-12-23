#pragma once

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <vector>

#include "vio/common/types.hpp"

namespace vio {

/**
 * @brief On-manifold IMU preintegrator (Forster et al. TRO 2017 / midpoint integration).
 *
 * State perturbation ordering in 15x15 covariance P and Jacobian J:
 *   [ dp (0..2), dtheta (3..5), dv (6..8), dba (9..11), dbg (12..14) ]
 *
 * Tangent space convention for SO(3): right perturbation
 *   R_true = R_nominal * Exp(dtheta)
 */
class ImuPreintegrator {
 public:
  ImuPreintegrator() = default;
  ImuPreintegrator(const ImuNoiseParams& noise,
                   const Eigen::Vector3d& init_ba,
                   const Eigen::Vector3d& init_bg);

  void reset(const Eigen::Vector3d& init_ba, const Eigen::Vector3d& init_bg);

  void pushSample(const ImuSample& sample);
  void integrateSamples(const std::vector<ImuSample>& samples);

  /**
   * @brief Re-integrate stored raw IMU samples if bias estimate drifted significantly.
   */
  void repropagate(const Eigen::Vector3d& new_ba, const Eigen::Vector3d& new_bg);

  /**
   * @brief First-order bias-corrected preintegrated measurements.
   */
  [[nodiscard]] Eigen::Vector3d correctedDeltaP(const Eigen::Vector3d& ba,
                                                const Eigen::Vector3d& bg) const noexcept;
  [[nodiscard]] Eigen::Vector3d correctedDeltaV(const Eigen::Vector3d& ba,
                                                const Eigen::Vector3d& bg) const noexcept;
  [[nodiscard]] Eigen::Quaterniond correctedDeltaQ(const Eigen::Vector3d& bg) const noexcept;

  /**
   * @brief Compute 15-dim IMU residual between two keyframes i and j:
   *   r = [ r_p, r_theta, r_v, r_ba, r_bg ]^T
   */
  [[nodiscard]] Eigen::Matrix<double, 15, 1> evaluateResidual(
      const Eigen::Vector3d& pi, const Eigen::Quaterniond& qi,
      const Eigen::Vector3d& vi, const Eigen::Vector3d& bai, const Eigen::Vector3d& bgi,
      const Eigen::Vector3d& pj, const Eigen::Quaterniond& qj,
      const Eigen::Vector3d& vj, const Eigen::Vector3d& baj, const Eigen::Vector3d& bgj,
      const Eigen::Vector3d& gravity_world) const noexcept;

  // Accessors
  [[nodiscard]] double deltaT() const noexcept { return sum_dt_; }
  [[nodiscard]] const Eigen::Vector3d& deltaP() const noexcept { return delta_p_; }
  [[nodiscard]] const Eigen::Vector3d& deltaV() const noexcept { return delta_v_; }
  [[nodiscard]] const Eigen::Quaterniond& deltaQ() const noexcept { return delta_q_; }
  [[nodiscard]] const Eigen::Vector3d& linearizedBa() const noexcept { return linearized_ba_; }
  [[nodiscard]] const Eigen::Vector3d& linearizedBg() const noexcept { return linearized_bg_; }

  [[nodiscard]] const Eigen::Matrix<double, 15, 15>& covariance() const noexcept { return cov_; }
  [[nodiscard]] Eigen::Matrix<double, 15, 15> sqrtInformation() const;

  // Bias Jacobians (3x3 blocks extracted from 15x15 state-to-bias sensitivities)
  [[nodiscard]] const Eigen::Matrix3d& dpDba() const noexcept { return dp_dba_; }
  [[nodiscard]] const Eigen::Matrix3d& dpDbg() const noexcept { return dp_dbg_; }
  [[nodiscard]] const Eigen::Matrix3d& dvDba() const noexcept { return dv_dba_; }
  [[nodiscard]] const Eigen::Matrix3d& dvDbg() const noexcept { return dv_dbg_; }
  [[nodiscard]] const Eigen::Matrix3d& dqDbg() const noexcept { return dq_dbg_; }

  [[nodiscard]] const std::vector<ImuSample>& rawSamples() const noexcept { return samples_; }

 private:
  void midpointStep(const ImuSample& s0, const ImuSample& s1, double dt);

  ImuNoiseParams noise_{};
  Eigen::Vector3d linearized_ba_{Eigen::Vector3d::Zero()};
  Eigen::Vector3d linearized_bg_{Eigen::Vector3d::Zero()};

  double sum_dt_{0.0};
  Eigen::Vector3d delta_p_{Eigen::Vector3d::Zero()};
  Eigen::Vector3d delta_v_{Eigen::Vector3d::Zero()};
  Eigen::Quaterniond delta_q_{Eigen::Quaterniond::Identity()};

  // Bias Jacobians
  Eigen::Matrix3d dp_dba_{Eigen::Matrix3d::Zero()};
  Eigen::Matrix3d dp_dbg_{Eigen::Matrix3d::Zero()};
  Eigen::Matrix3d dv_dba_{Eigen::Matrix3d::Zero()};
  Eigen::Matrix3d dv_dbg_{Eigen::Matrix3d::Zero()};
  Eigen::Matrix3d dq_dbg_{Eigen::Matrix3d::Zero()};

  // 15x15 error-state covariance & continuous/discrete noise
  Eigen::Matrix<double, 15, 15> cov_{Eigen::Matrix<double, 15, 15>::Zero()};
  Eigen::Matrix<double, 18, 18> noise_cov_{Eigen::Matrix<double, 18, 18>::Zero()};

  std::vector<ImuSample> samples_;
};

}  // namespace vio
