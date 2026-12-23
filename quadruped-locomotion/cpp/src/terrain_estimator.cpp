#include "locomotion/terrain_estimator.hpp"

#include <algorithm>
#include <cmath>

namespace locomotion {

BlindTerrainEstimator::BlindTerrainEstimator() {
  init_zero();
}

void BlindTerrainEstimator::init_zero() {
  conv1_.init_zero(HIST_FEAT_DIM, 48, 5, 2, HISTORY_LEN);  // -> (48, 11)
  conv2_.init_zero(48, 48, 5, 2, conv1_.t_out());          // -> (48, 4)
  const int flat_dim = 48 * conv2_.t_out();                // 192
  fc1_.init_zero(flat_dim + KIN_FEAT_DIM, 128);            // 216 -> 128
  fc2_.init_zero(128, 64);
  fc_hmap_.init_zero(64, HEIGHT_MAP_DIM);
  fc_proj_.init_zero(HEIGHT_MAP_DIM, TERRAIN_LATENT_DIM);

  buf1_ = RowMajorMatrixXf::Zero(48, conv1_.t_out());
  buf2_ = RowMajorMatrixXf::Zero(48, conv2_.t_out());
  combined_in_ = Eigen::VectorXf::Zero(flat_dim + KIN_FEAT_DIM);
  h1_ = Eigen::VectorXf::Zero(128);
  h2_ = Eigen::VectorXf::Zero(64);
  hmap_vec_ = Eigen::VectorXf::Zero(HEIGHT_MAP_DIM);
  latent_vec_ = Eigen::VectorXf::Zero(TERRAIN_LATENT_DIM);
}

bool BlindTerrainEstimator::load(const WeightStore& store) {
  init_zero();
  if (!conv1_.load(store, "terrain.conv1", HIST_FEAT_DIM, 48, 5, 2, HISTORY_LEN)) return false;
  if (!conv2_.load(store, "terrain.conv2", 48, 48, 5, 2, conv1_.t_out())) return false;
  const int flat_dim = 48 * conv2_.t_out();
  if (!fc1_.load(store, "terrain.fc1", flat_dim + KIN_FEAT_DIM, 128)) return false;
  if (!fc2_.load(store, "terrain.fc2", 128, 64)) return false;
  if (!fc_hmap_.load(store, "terrain.fc_hmap", 64, HEIGHT_MAP_DIM)) return false;
  if (!fc_proj_.load(store, "terrain.fc_proj", HEIGHT_MAP_DIM, TERRAIN_LATENT_DIM)) return false;
  return true;
}

void BlindTerrainEstimator::compute_kinematics_and_forces(const RobotState& state,
                                                          TerrainEstimate& out) {
  for (int leg = 0; leg < NUM_LEGS; ++leg) {
    const int idx = leg * JOINTS_PER_LEG;
    const float q0 = state.q[idx + 0];
    const float q1 = state.q[idx + 1];
    const float q2 = state.q[idx + 2];

    const float s0 = std::sin(q0);
    const float c0 = std::cos(q0);
    const float s1 = std::sin(q1);
    const float c1 = std::cos(q1);
    const float q12 = q1 + q2;
    const float s12 = std::sin(q12);
    const float c12 = std::cos(q12);

    const float px_local = -L_THIGH * s1 - L_CALF * s12;
    const float py_local = THIGH_Y_OFFSET[leg];
    const float pz_local = -L_THIGH * c1 - L_CALF * c12;

    const float px = HIP_X[leg] + px_local;
    const float py = HIP_Y[leg] + py_local * c0 - pz_local * s0;
    const float pz = py_local * s0 + pz_local * c0;

    out.foot_pos_body[leg * 3 + 0] = px;
    out.foot_pos_body[leg * 3 + 1] = py;
    out.foot_pos_body[leg * 3 + 2] = pz;

    // 3x3 analytical foot Jacobian J = dp / dq
    const float dpx_dq1 = -L_THIGH * c1 - L_CALF * c12;
    const float dpx_dq2 = -L_CALF * c12;
    const float dpz_l_dq1 = L_THIGH * s1 + L_CALF * s12;
    const float dpz_l_dq2 = L_CALF * s12;

    Eigen::Matrix3f J;
    J(0, 0) = 0.0f;
    J(1, 0) = -py_local * s0 - pz_local * c0;
    J(2, 0) = py_local * c0 - pz_local * s0;

    J(0, 1) = dpx_dq1;
    J(1, 1) = -dpz_l_dq1 * s0;
    J(2, 1) = dpz_l_dq1 * c0;

    J(0, 2) = dpx_dq2;
    J(1, 2) = -dpz_l_dq2 * s0;
    J(2, 2) = dpz_l_dq2 * c0;

    Eigen::Vector3f tau_leg(state.tau_meas[idx + 0],
                            state.tau_meas[idx + 1],
                            state.tau_meas[idx + 2]);

    // Damped least-squares pseudo-inverse of J^T: f_grf = -(J J^T + lambda I)^-1 J tau
    Eigen::Matrix3f JJt = J * J.transpose();
    JJt(0, 0) += 1e-4f;
    JJt(1, 1) += 1e-4f;
    JJt(2, 2) += 1e-4f;
    Eigen::Vector3f rhs = -J * tau_leg;
    Eigen::Vector3f f_grf = JJt.ldlt().solve(rhs);

    out.foot_force_est[leg * 3 + 0] = f_grf(0);
    out.foot_force_est[leg * 3 + 1] = f_grf(1);
    out.foot_force_est[leg * 3 + 2] = f_grf(2);

    const float fz = std::max(0.0f, f_grf(2));
    // Smooth sigmoid-like contact probability around 12 N threshold
    out.contact_prob[leg] = 1.0f / (1.0f + std::exp(-0.25f * (fz - 12.0f)));
    const float ftan = std::hypot(f_grf(0), f_grf(1));
    out.slip_ratio[leg] = fz > 3.0f ? (ftan / fz) : 0.0f;
  }
}

void BlindTerrainEstimator::infer(const RobotState& state,
                                  const Eigen::Ref<const RowMajorMatrixXf>& hist_window,
                                  TerrainEstimate& out) const {
  compute_kinematics_and_forces(state, out);

  conv1_.forward(hist_window, buf1_, true);
  conv2_.forward(buf1_, buf2_, true);

  const int flat_dim = static_cast<int>(buf2_.size());
  Eigen::Map<const Eigen::VectorXf> flat(buf2_.data(), flat_dim);
  combined_in_.head(flat_dim) = flat;

  for (int i = 0; i < NUM_LEGS * 3; ++i) {
    combined_in_(flat_dim + i) = out.foot_pos_body[i];
    combined_in_(flat_dim + 12 + i) = out.foot_force_est[i] * 0.01f;
  }

  fc1_.forward(combined_in_, h1_, true);
  fc2_.forward(h1_, h2_, true);
  fc_hmap_.forward(h2_, hmap_vec_, false);
  fc_proj_.forward(hmap_vec_, latent_vec_, true);

  for (int i = 0; i < HEIGHT_MAP_DIM; ++i) {
    out.height_map[i] = hmap_vec_(i);
  }
  for (int i = 0; i < TERRAIN_LATENT_DIM; ++i) {
    out.terrain_latent[i] = latent_vec_(i);
  }
}

}  // namespace locomotion
