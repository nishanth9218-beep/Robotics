#pragma once

#include <Eigen/Dense>

#include "locomotion/nn_layers.hpp"
#include "locomotion/types.hpp"

namespace locomotion {

// Differentiator #2: Blind Proprioceptive Terrain Height-Map Estimator.
// Estimates a 99-cell (11x9) robot-centric local terrain height map and contact/slip
// mechanics purely from joint positions, velocities, torques, and IMU signals—without
// depth cameras or LiDAR.
class BlindTerrainEstimator {
 public:
  BlindTerrainEstimator();

  void init_zero();
  bool load(const WeightStore& store);

  // Analytical Forward Kinematics + Foot Jacobian GRF / contact / slip estimation.
  static void compute_kinematics_and_forces(const RobotState& state, TerrainEstimate& out);

  // Full inference: computes kinematics/GRF + temporal height-map decoding.
  void infer(const RobotState& state,
             const Eigen::Ref<const RowMajorMatrixXf>& hist_window,
             TerrainEstimate& out) const;

 private:
  Conv1DLayer conv1_;
  Conv1DLayer conv2_;
  LinearLayer fc1_;
  LinearLayer fc2_;
  LinearLayer fc_hmap_;
  LinearLayer fc_proj_;

  mutable RowMajorMatrixXf buf1_;
  mutable RowMajorMatrixXf buf2_;
  mutable Eigen::VectorXf combined_in_;
  mutable Eigen::VectorXf h1_;
  mutable Eigen::VectorXf h2_;
  mutable Eigen::VectorXf hmap_vec_;
  mutable Eigen::VectorXf latent_vec_;
};

}  // namespace locomotion
