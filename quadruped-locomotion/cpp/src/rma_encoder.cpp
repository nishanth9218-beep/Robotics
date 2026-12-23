#include "locomotion/rma_encoder.hpp"

#include <algorithm>

namespace locomotion {

RMAEncoder::RMAEncoder() {
  init_zero();
}

void RMAEncoder::init_zero() {
  conv1_.init_zero(HIST_FEAT_DIM, 64, 5, 1, HISTORY_LEN);     // -> (64, 21)
  conv2_.init_zero(64, 64, 5, 2, conv1_.t_out());             // -> (64, 9)
  conv3_.init_zero(64, 64, 3, 2, conv2_.t_out());             // -> (64, 4)
  const int flat_dim = 64 * conv3_.t_out();                   // 256
  fc1_.init_zero(flat_dim, 64);
  fc_latent_.init_zero(64, RMA_LATENT_DIM);
  fc_aux_.init_zero(64, RMA_AUX_DIM);

  buf1_ = RowMajorMatrixXf::Zero(64, conv1_.t_out());
  buf2_ = RowMajorMatrixXf::Zero(64, conv2_.t_out());
  buf3_ = RowMajorMatrixXf::Zero(64, conv3_.t_out());
  hidden_ = Eigen::VectorXf::Zero(64);
  latent_vec_ = Eigen::VectorXf::Zero(RMA_LATENT_DIM);
  aux_vec_ = Eigen::VectorXf::Zero(RMA_AUX_DIM);
}

bool RMAEncoder::load(const WeightStore& store) {
  init_zero();
  if (!conv1_.load(store, "rma.conv1", HIST_FEAT_DIM, 64, 5, 1, HISTORY_LEN)) return false;
  if (!conv2_.load(store, "rma.conv2", 64, 64, 5, 2, conv1_.t_out())) return false;
  if (!conv3_.load(store, "rma.conv3", 64, 64, 3, 2, conv2_.t_out())) return false;
  const int flat_dim = 64 * conv3_.t_out();
  if (!fc1_.load(store, "rma.fc1", flat_dim, 64)) return false;
  if (!fc_latent_.load(store, "rma.fc_latent", 64, RMA_LATENT_DIM)) return false;
  if (!fc_aux_.load(store, "rma.fc_aux", 64, RMA_AUX_DIM)) return false;
  return true;
}

void RMAEncoder::infer(const Eigen::Ref<const RowMajorMatrixXf>& hist_window,
                       RMAEstimate& out) const {
  conv1_.forward(hist_window, buf1_, true);
  conv2_.forward(buf1_, buf2_, true);
  conv3_.forward(buf2_, buf3_, true);

  Eigen::Map<const Eigen::VectorXf> flat(buf3_.data(), buf3_.size());
  fc1_.forward(flat, hidden_, true);
  fc_latent_.forward(hidden_, latent_vec_, false);
  fc_aux_.forward(hidden_, aux_vec_, false);

  for (int i = 0; i < RMA_LATENT_DIM; ++i) {
    out.latent[i] = latent_vec_(i);
  }
  out.friction_est = std::clamp(aux_vec_(0), 0.02f, 2.0f);
  out.slope_x_est = std::clamp(aux_vec_(1), -0.8f, 0.8f);
  out.slope_y_est = std::clamp(aux_vec_(2), -0.8f, 0.8f);
  out.payload_kg_est = std::clamp(aux_vec_(3), 0.0f, 15.0f);
}

}  // namespace locomotion
