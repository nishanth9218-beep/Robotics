#pragma once

#include <Eigen/Dense>

#include "locomotion/nn_layers.hpp"
#include "locomotion/types.hpp"

namespace locomotion {

// Differentiator #1: Rapid Motor Adaptation (RMA) Online Latent Encoder.
// Consumes the last 50 ms (25 ticks @ 500 Hz) of proprioceptive state-action history
// via a causal 1D Temporal CNN to infer latent environment extrinsics z_hat
// (friction, slope, payload mass) with zero dynamic heap allocation at runtime.
class RMAEncoder {
 public:
  RMAEncoder();

  void init_zero();
  bool load(const WeightStore& store);

  // hist_window: (HIST_FEAT_DIM, HISTORY_LEN) RowMajor, oldest column 0 -> newest column 24.
  void infer(const Eigen::Ref<const RowMajorMatrixXf>& hist_window, RMAEstimate& out) const;

 private:
  Conv1DLayer conv1_;
  Conv1DLayer conv2_;
  Conv1DLayer conv3_;
  LinearLayer fc1_;
  LinearLayer fc_latent_;
  LinearLayer fc_aux_;

  // Pre-allocated scratch buffers for zero-allocation 500 Hz execution
  mutable RowMajorMatrixXf buf1_;
  mutable RowMajorMatrixXf buf2_;
  mutable RowMajorMatrixXf buf3_;
  mutable Eigen::VectorXf hidden_;
  mutable Eigen::VectorXf latent_vec_;
  mutable Eigen::VectorXf aux_vec_;
};

}  // namespace locomotion
