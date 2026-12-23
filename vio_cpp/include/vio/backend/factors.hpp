#pragma once

#include <ceres/ceres.h>
#include <ceres/manifold.h>
#include <Eigen/Core>
#include <Eigen/Geometry>
#include <memory>
#include <vector>

#include "vio/imu/preintegrator.hpp"
#include "vio/math/lie_groups.hpp"

namespace vio::backend {

/**
 * @brief Convert a 3-column right-perturbation SO(3) Jacobian J_theta (m x 3)
 *        into a 4-column ambient quaternion Jacobian J_q (m x 4) matching PoseManifold::PlusJacobian.
 *        Quaternion storage order: [qx, qy, qz, qw].
 */
template <int Rows>
inline void tangentToAmbientQuatJacobian(
    const Eigen::Quaterniond& q_in,
    const Eigen::Matrix<double, Rows, 3>& J_theta,
    Eigen::Ref<Eigen::Matrix<double, Rows, 4, Eigen::RowMajor>> J_q) noexcept {
  const Eigen::Quaterniond q = q_in.normalized();
  // 4 * Q_plus^T  (3 x 4)
  Eigen::Matrix<double, 3, 4> lift;
  lift <<  2.0 * q.w(),  2.0 * q.z(), -2.0 * q.y(), -2.0 * q.x(),
          -2.0 * q.z(),  2.0 * q.w(),  2.0 * q.x(), -2.0 * q.y(),
           2.0 * q.y(), -2.0 * q.x(),  2.0 * q.w(), -2.0 * q.z();
  J_q.noalias() = J_theta * lift;
}

inline void tangentToAmbientQuatJacobianDyn(
    const Eigen::Quaterniond& q_in,
    const Eigen::MatrixXd& J_theta,
    Eigen::Ref<Eigen::Matrix<double, Eigen::Dynamic, 4, Eigen::RowMajor>> J_q) {
  const Eigen::Quaterniond q = q_in.normalized();
  Eigen::Matrix<double, 3, 4> lift;
  lift <<  2.0 * q.w(),  2.0 * q.z(), -2.0 * q.y(), -2.0 * q.x(),
          -2.0 * q.z(),  2.0 * q.w(),  2.0 * q.x(), -2.0 * q.y(),
           2.0 * q.y(), -2.0 * q.x(),  2.0 * q.w(), -2.0 * q.z();
  J_q.noalias() = J_theta * lift;
}

/**
 * @brief Ceres Manifold for SE(3) pose parameter block [px, py, pz, qx, qy, qz, qw].
 *        Tangent vector: [dp (3), dtheta (3)] with right SO(3) perturbation:
 *        R' = R * Exp(dtheta).
 */
class PoseManifold final : public ceres::Manifold {
 public:
  int AmbientSize() const override { return 7; }
  int TangentSize() const override { return 6; }

  bool Plus(const double* x, const double* delta, double* x_plus_delta) const override {
    Eigen::Map<const Eigen::Vector3d> p(x);
    Eigen::Map<const Eigen::Quaterniond> q(x + 3);
    Eigen::Map<const Eigen::Vector3d> dp(delta);
    Eigen::Map<const Eigen::Vector3d> dtheta(delta + 3);

    Eigen::Map<Eigen::Vector3d> p_out(x_plus_delta);
    Eigen::Map<Eigen::Quaterniond> q_out(x_plus_delta + 3);

    p_out = p + dp;
    q_out = (q.normalized() * math::expSO3Quat(dtheta)).normalized();
    return true;
  }

  bool PlusJacobian(const double* x, double* jacobian) const override {
    Eigen::Map<const Eigen::Quaterniond> q_in(x + 3);
    const Eigen::Quaterniond q = q_in.normalized();
    Eigen::Map<Eigen::Matrix<double, 7, 6, Eigen::RowMajor>> J(jacobian);
    J.setZero();
    J.block<3, 3>(0, 0).setIdentity();
    // d(q * Exp(dtheta)) / d(dtheta) at 0, row order [qx, qy, qz, qw]
    J(3, 3) =  0.5 * q.w(); J(3, 4) = -0.5 * q.z(); J(3, 5) =  0.5 * q.y();
    J(4, 3) =  0.5 * q.z(); J(4, 4) =  0.5 * q.w(); J(4, 5) = -0.5 * q.x();
    J(5, 3) = -0.5 * q.y(); J(5, 4) =  0.5 * q.x(); J(5, 5) =  0.5 * q.w();
    J(6, 3) = -0.5 * q.x(); J(6, 4) = -0.5 * q.y(); J(6, 5) = -0.5 * q.z();
    return true;
  }

  bool RightMultiplyByPlusJacobian(const double* x,
                                   const int num_rows,
                                   const double* ambient_matrix,
                                   double* tangent_matrix) const override {
    Eigen::Matrix<double, 7, 6, Eigen::RowMajor> plus_jac;
    PlusJacobian(x, plus_jac.data());
    Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, 7, Eigen::RowMajor>> A(
        ambient_matrix, num_rows, 7);
    Eigen::Map<Eigen::Matrix<double, Eigen::Dynamic, 6, Eigen::RowMajor>> T(
        tangent_matrix, num_rows, 6);
    T.noalias() = A * plus_jac;
    return true;
  }

  bool Minus(const double* y, const double* x, double* y_minus_x) const override {
    Eigen::Map<const Eigen::Vector3d> py(y);
    Eigen::Map<const Eigen::Quaterniond> qy(y + 3);
    Eigen::Map<const Eigen::Vector3d> px(x);
    Eigen::Map<const Eigen::Quaterniond> qx(x + 3);

    Eigen::Map<Eigen::Vector3d> dp(y_minus_x);
    Eigen::Map<Eigen::Vector3d> dtheta(y_minus_x + 3);

    dp = py - px;
    const Eigen::Quaterniond dq = (qx.normalized().conjugate() * qy.normalized()).normalized();
    dtheta = math::logSO3(dq);
    return true;
  }

  bool MinusJacobian(const double* x, double* jacobian) const override {
    Eigen::Map<const Eigen::Quaterniond> q_in(x + 3);
    const Eigen::Quaterniond q = q_in.normalized();
    Eigen::Map<Eigen::Matrix<double, 6, 7, Eigen::RowMajor>> J(jacobian);
    J.setZero();
    J.block<3, 3>(0, 0).setIdentity();
    J(3, 3) =  2.0 * q.w(); J(3, 4) =  2.0 * q.z(); J(3, 5) = -2.0 * q.y(); J(3, 6) = -2.0 * q.x();
    J(4, 3) = -2.0 * q.z(); J(4, 4) =  2.0 * q.w(); J(4, 5) =  2.0 * q.x(); J(4, 6) = -2.0 * q.y();
    J(5, 3) =  2.0 * q.y(); J(5, 4) = -2.0 * q.x(); J(5, 5) =  2.0 * q.w(); J(5, 6) = -2.0 * q.z();
    return true;
  }
};

/**
 * @brief Analytical 15-DoF IMU preintegration factor between keyframes i and j.
 *
 * Parameter blocks:
 *   0: pose_i [7] = [px, py, pz, qx, qy, qz, qw]
 *   1: sb_i   [9] = [vx, vy, vz, bax, bay, baz, bgx, bgy, bgz]
 *   2: pose_j [7]
 *   3: sb_j   [9]
 */
class ImuPreintegrationFactor final : public ceres::SizedCostFunction<15, 7, 9, 7, 9> {
 public:
  ImuPreintegrationFactor(const ImuPreintegrator& preint,
                          const Eigen::Vector3d& gravity_world)
      : preint_(preint),
        gravity_(gravity_world),
        sqrt_info_(preint.sqrtInformation()) {}

  bool Evaluate(double const* const* parameters,
                double* residuals,
                double** jacobians) const override {
    Eigen::Map<const Eigen::Vector3d> pi(parameters[0]);
    Eigen::Map<const Eigen::Quaterniond> qi_raw(parameters[0] + 3);
    const Eigen::Quaterniond qi = qi_raw.normalized();

    Eigen::Map<const Eigen::Vector3d> vi(parameters[1]);
    Eigen::Map<const Eigen::Vector3d> bai(parameters[1] + 3);
    Eigen::Map<const Eigen::Vector3d> bgi(parameters[1] + 6);

    Eigen::Map<const Eigen::Vector3d> pj(parameters[2]);
    Eigen::Map<const Eigen::Quaterniond> qj_raw(parameters[2] + 3);
    const Eigen::Quaterniond qj = qj_raw.normalized();

    Eigen::Map<const Eigen::Vector3d> vj(parameters[3]);
    Eigen::Map<const Eigen::Vector3d> baj(parameters[3] + 3);
    Eigen::Map<const Eigen::Vector3d> bgj(parameters[3] + 6);

    const Eigen::Matrix<double, 15, 1> raw_res =
        preint_.evaluateResidual(pi, qi, vi, bai, bgi, pj, qj, vj, baj, bgj, gravity_);

    Eigen::Map<Eigen::Matrix<double, 15, 1>> res(residuals);
    res.noalias() = sqrt_info_ * raw_res;

    if (!jacobians) {
      return true;
    }

    const double dt = preint_.deltaT();
    const double dt2_half = 0.5 * dt * dt;
    const Eigen::Matrix3d Ri = qi.toRotationMatrix();
    const Eigen::Matrix3d Ri_T = Ri.transpose();

    const Eigen::Vector3d dp_term = pj - pi - vi * dt - gravity_ * dt2_half;
    const Eigen::Vector3d dv_term = vj - vi - gravity_ * dt;

    const Eigen::Quaterniond dq_corr = preint_.correctedDeltaQ(bgi);
    const Eigen::Quaterniond q_err = (dq_corr.conjugate() * qi.conjugate() * qj).normalized();
    const Eigen::Vector3d r_theta = math::logSO3(q_err);
    const Eigen::Matrix3d Jr_inv = math::rightJacobianInvSO3(r_theta);
    const Eigen::Matrix3d R_j_to_i = (qj.conjugate() * qi).toRotationMatrix();

    // Precompute dr_theta / dbg_i:
    // q_err = Exp(-dq_dbg * dbg) * dq_0^{-1} * qi^{-1} * qj
    // Using R_err(bgi + db) = Exp(-Jr(dq_dbg*dbg_step) * dq_dbg * db) * R_err(bgi)
    // Wait: at bgi, delta_q_corr = delta_q * Exp(phi_bg) where phi_bg = dq_dbg * (bgi - bg_lin).
    // Perturbing bgi -> bgi + d:
    //   delta_q_corr' = delta_q * Exp(phi_bg + dq_dbg * d)
    //                 \approx delta_q_corr * Exp(Jr(phi_bg) * dq_dbg * d)
    //   => R_err' = Exp(-Jr(phi_bg)*dq_dbg*d) * R_err
    //             = R_err * Exp(-R_err^T * Jr(phi_bg) * dq_dbg * d)
    //   => d(r_theta)/d(bgi) = -Jr_inv(r_theta) * R_err^T * Jr(phi_bg) * dq_dbg
    const Eigen::Vector3d phi_bg = preint_.dqDbg() * (bgi - preint_.linearizedBg());
    const Eigen::Matrix3d Jr_phi_bg = math::rightJacobianSO3(phi_bg);
    const Eigen::Matrix3d R_err_T = q_err.toRotationMatrix().transpose();
    const Eigen::Matrix3d drtheta_dbgi = -Jr_inv * R_err_T * Jr_phi_bg * preint_.dqDbg();

    if (jacobians[0]) {
      Eigen::Matrix<double, 15, 6> Jt = Eigen::Matrix<double, 15, 6>::Zero();
      // d / dpi
      Jt.block<3, 3>(0, 0) = -Ri_T;
      // d / dtheta_i
      Jt.block<3, 3>(0, 3) = math::skew(Ri_T * dp_term);
      Jt.block<3, 3>(3, 3) = -Jr_inv * R_j_to_i;
      Jt.block<3, 3>(6, 3) = math::skew(Ri_T * dv_term);

      const Eigen::Matrix<double, 15, 6> J_w = sqrt_info_ * Jt;
      Eigen::Map<Eigen::Matrix<double, 15, 7, Eigen::RowMajor>> J0(jacobians[0]);
      J0.leftCols<3>() = J_w.leftCols<3>();
      tangentToAmbientQuatJacobian<15>(qi, J_w.rightCols<3>(), J0.rightCols<4>());
    }

    if (jacobians[1]) {
      Eigen::Matrix<double, 15, 9> Jt = Eigen::Matrix<double, 15, 9>::Zero();
      // d / dvi
      Jt.block<3, 3>(0, 0) = -Ri_T * dt;
      Jt.block<3, 3>(6, 0) = -Ri_T;
      // d / dbai
      Jt.block<3, 3>(0, 3) = -preint_.dpDba();
      Jt.block<3, 3>(6, 3) = -preint_.dvDba();
      Jt.block<3, 3>(9, 3) = -Eigen::Matrix3d::Identity();
      // d / dbgi
      Jt.block<3, 3>(0, 6) = -preint_.dpDbg();
      Jt.block<3, 3>(3, 6) = drtheta_dbgi;
      Jt.block<3, 3>(6, 6) = -preint_.dvDbg();
      Jt.block<3, 3>(12, 6) = -Eigen::Matrix3d::Identity();

      Eigen::Map<Eigen::Matrix<double, 15, 9, Eigen::RowMajor>> J1(jacobians[1]);
      J1.noalias() = sqrt_info_ * Jt;
    }

    if (jacobians[2]) {
      Eigen::Matrix<double, 15, 6> Jt = Eigen::Matrix<double, 15, 6>::Zero();
      // d / dpj
      Jt.block<3, 3>(0, 0) = Ri_T;
      // d / dtheta_j
      Jt.block<3, 3>(3, 3) = Jr_inv;

      const Eigen::Matrix<double, 15, 6> J_w = sqrt_info_ * Jt;
      Eigen::Map<Eigen::Matrix<double, 15, 7, Eigen::RowMajor>> J2(jacobians[2]);
      J2.leftCols<3>() = J_w.leftCols<3>();
      tangentToAmbientQuatJacobian<15>(qj, J_w.rightCols<3>(), J2.rightCols<4>());
    }

    if (jacobians[3]) {
      Eigen::Matrix<double, 15, 9> Jt = Eigen::Matrix<double, 15, 9>::Zero();
      // d / dvj
      Jt.block<3, 3>(6, 0) = Ri_T;
      // d / dbaj
      Jt.block<3, 3>(9, 3) = Eigen::Matrix3d::Identity();
      // d / dbgj
      Jt.block<3, 3>(12, 6) = Eigen::Matrix3d::Identity();

      Eigen::Map<Eigen::Matrix<double, 15, 9, Eigen::RowMajor>> J3(jacobians[3]);
      J3.noalias() = sqrt_info_ * Jt;
    }

    return true;
  }

 private:
  const ImuPreintegrator& preint_;
  Eigen::Vector3d gravity_;
  Eigen::Matrix<double, 15, 15> sqrt_info_;
};

/**
 * @brief Inverse-depth visual reprojection factor on normalized image plane.
 *
 * Landmark is anchored in host keyframe i with normalized observation (u_i, v_i, 1)
 * and inverse depth lambda = 1 / z_i.
 * Extrinsic transform T_BC = (R_BC, t_BC) maps Camera -> Body.
 *
 * Residual (2D):
 *   r = sqrt_info * ( [p_cj.x / p_cj.z, p_cj.y / p_cj.z] - [u_j, v_j] )
 *
 * Parameter blocks:
 *   0: pose_i [7]
 *   1: pose_j [7]
 *   2: inv_depth [1]
 */
class VisualReprojectionFactor final : public ceres::SizedCostFunction<2, 7, 7, 1> {
 public:
  VisualReprojectionFactor(const Eigen::Vector2d& pts_i,
                           const Eigen::Vector2d& pts_j,
                           const Eigen::Matrix3d& R_bc,
                           const Eigen::Vector3d& t_bc,
                           const Eigen::Matrix2d& sqrt_info)
      : pts_i_(pts_i),
        pts_j_(pts_j),
        R_bc_(R_bc),
        t_bc_(t_bc),
        sqrt_info_(sqrt_info) {}

  bool Evaluate(double const* const* parameters,
                double* residuals,
                double** jacobians) const override {
    Eigen::Map<const Eigen::Vector3d> pi(parameters[0]);
    Eigen::Map<const Eigen::Quaterniond> qi_raw(parameters[0] + 3);
    const Eigen::Quaterniond qi = qi_raw.normalized();
    const Eigen::Matrix3d Ri = qi.toRotationMatrix();

    Eigen::Map<const Eigen::Vector3d> pj(parameters[1]);
    Eigen::Map<const Eigen::Quaterniond> qj_raw(parameters[1] + 3);
    const Eigen::Quaterniond qj = qj_raw.normalized();
    const Eigen::Matrix3d Rj = qj.toRotationMatrix();

    const double inv_depth = parameters[2][0];
    const double depth = 1.0 / std::max(inv_depth, 1e-4);

    // Transform from camera i -> body i -> world -> body j -> camera j
    const Eigen::Vector3d p_ci(pts_i_.x() * depth, pts_i_.y() * depth, depth);
    const Eigen::Vector3d p_bi = R_bc_ * p_ci + t_bc_;
    const Eigen::Vector3d p_w = Ri * p_bi + pi;
    const Eigen::Vector3d p_bj = Rj.transpose() * (p_w - pj);
    const Eigen::Vector3d p_cj = R_bc_.transpose() * (p_bj - t_bc_);

    const double z = p_cj.z();
    const double inv_z = (std::abs(z) > 1e-6) ? (1.0 / z) : 1e6;
    const double inv_z2 = inv_z * inv_z;

    Eigen::Map<Eigen::Vector2d> res(residuals);
    const Eigen::Vector2d proj(p_cj.x() * inv_z, p_cj.y() * inv_z);
    res.noalias() = sqrt_info_ * (proj - pts_j_);

    if (!jacobians) {
      return true;
    }

    Eigen::Matrix<double, 2, 3> reduce;
    reduce << inv_z, 0.0, -p_cj.x() * inv_z2,
              0.0, inv_z, -p_cj.y() * inv_z2;
    const Eigen::Matrix<double, 2, 3> J_proj = sqrt_info_ * reduce;
    const Eigen::Matrix3d R_cb = R_bc_.transpose();
    const Eigen::Matrix3d Rj_T = Rj.transpose();
    const Eigen::Matrix3d R_cj_w = R_cb * Rj_T;

    if (jacobians[0]) {
      Eigen::Matrix<double, 2, 6> Jt;
      // dp_cj / dpi = R_cb * Rj^T
      Jt.leftCols<3>().noalias() = J_proj * R_cj_w;
      // dp_cj / dtheta_i = -R_cb * Rj^T * Ri * [p_bi]_x
      Jt.rightCols<3>().noalias() = J_proj * (-R_cj_w * Ri * math::skew(p_bi));

      Eigen::Map<Eigen::Matrix<double, 2, 7, Eigen::RowMajor>> J0(jacobians[0]);
      J0.leftCols<3>() = Jt.leftCols<3>();
      tangentToAmbientQuatJacobian<2>(qi, Jt.rightCols<3>(), J0.rightCols<4>());
    }

    if (jacobians[1]) {
      Eigen::Matrix<double, 2, 6> Jt;
      // dp_cj / dpj = -R_cb * Rj^T
      Jt.leftCols<3>().noalias() = J_proj * (-R_cj_w);
      // dp_cj / dtheta_j = R_cb * [p_bj]_x
      Jt.rightCols<3>().noalias() = J_proj * (R_cb * math::skew(p_bj));

      Eigen::Map<Eigen::Matrix<double, 2, 7, Eigen::RowMajor>> J1(jacobians[1]);
      J1.leftCols<3>() = Jt.leftCols<3>();
      tangentToAmbientQuatJacobian<2>(qj, Jt.rightCols<3>(), J1.rightCols<4>());
    }

    if (jacobians[2]) {
      // dp_ci / d(inv_depth) = -p_ci / inv_depth = -[u_i, v_i, 1]^T / inv_depth^2
      const Eigen::Vector3d unit_ray(pts_i_.x(), pts_i_.y(), 1.0);
      const Eigen::Vector3d dp_cj_dinv =
          -R_cj_w * Ri * R_bc_ * (unit_ray / (inv_depth * inv_depth));
      Eigen::Map<Eigen::Vector2d> J2(jacobians[2]);
      J2.noalias() = J_proj * dp_cj_dinv;
    }

    return true;
  }

 private:
  Eigen::Vector2d pts_i_;
  Eigen::Vector2d pts_j_;
  Eigen::Matrix3d R_bc_;
  Eigen::Vector3d t_bc_;
  Eigen::Matrix2d sqrt_info_;
};

/**
 * @brief Soft prior on a pose [7] or speed-bias [9] for gauge fixing / initialization.
 */
class PosePriorFactor final : public ceres::SizedCostFunction<6, 7> {
 public:
  PosePriorFactor(const Eigen::Vector3d& p_prior,
                  const Eigen::Quaterniond& q_prior,
                  const Eigen::Matrix<double, 6, 1>& sqrt_info_diag)
      : p_prior_(p_prior),
        q_prior_(q_prior.normalized()),
        sqrt_info_diag_(sqrt_info_diag) {}

  bool Evaluate(double const* const* parameters,
                double* residuals,
                double** jacobians) const override {
    Eigen::Map<const Eigen::Vector3d> p(parameters[0]);
    Eigen::Map<const Eigen::Quaterniond> q_raw(parameters[0] + 3);
    const Eigen::Quaterniond q = q_raw.normalized();

    const Eigen::Quaterniond dq = (q_prior_.conjugate() * q).normalized();
    const Eigen::Vector3d r_theta = math::logSO3(dq);

    Eigen::Map<Eigen::Matrix<double, 6, 1>> res(residuals);
    res.head<3>() = sqrt_info_diag_.head<3>().cwiseProduct(p - p_prior_);
    res.tail<3>() = sqrt_info_diag_.tail<3>().cwiseProduct(r_theta);

    if (jacobians && jacobians[0]) {
      Eigen::Matrix<double, 6, 6> Jt = Eigen::Matrix<double, 6, 6>::Zero();
      Jt.block<3, 3>(0, 0) = sqrt_info_diag_.head<3>().asDiagonal();
      Jt.block<3, 3>(3, 3) =
          sqrt_info_diag_.tail<3>().asDiagonal() * math::rightJacobianInvSO3(r_theta);

      Eigen::Map<Eigen::Matrix<double, 6, 7, Eigen::RowMajor>> J0(jacobians[0]);
      J0.leftCols<3>() = Jt.leftCols<3>();
      tangentToAmbientQuatJacobian<6>(q, Jt.rightCols<3>(), J0.rightCols<4>());
    }
    return true;
  }

 private:
  Eigen::Vector3d p_prior_;
  Eigen::Quaterniond q_prior_;
  Eigen::Matrix<double, 6, 1> sqrt_info_diag_;
};

}  // namespace vio::backend
