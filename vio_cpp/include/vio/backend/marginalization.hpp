#pragma once

#include <ceres/ceres.h>
#include <Eigen/Core>
#include <Eigen/Geometry>
#include <memory>
#include <unordered_map>
#include <vector>

#include "vio/backend/factors.hpp"

namespace vio::backend {

struct ResidualBlockInfo {
  std::unique_ptr<ceres::CostFunction> cost_function;
  std::unique_ptr<ceres::LossFunction> loss_function;
  std::vector<double*> parameter_blocks;
  std::vector<int> drop_indices;  // indices in parameter_blocks to marginalize

  std::vector<Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> jacobians;
  Eigen::VectorXd residuals;

  void evaluate();
};

/**
 * @brief Builds Schur-complement prior (J_p, e_p) over remaining state blocks
 *        when oldest keyframe + landmarks are marginalized out of the sliding window.
 */
class MarginalizationInfo {
 public:
  void addResidualBlock(std::unique_ptr<ResidualBlockInfo> block);
  void marginalize();

  [[nodiscard]] bool valid() const noexcept { return valid_; }
  [[nodiscard]] std::vector<double*> getKeptParameterBlocks(
      const std::unordered_map<double*, double*>& addr_remap) const;

  // Linearized prior representation: r(x) = linearized_residuals_ + linearized_jacobians_ * dx
  int keep_block_size_sum_{0};
  std::vector<int> keep_block_sizes_;          // ambient sizes (7 or 9)
  std::vector<int> keep_block_local_sizes_;    // tangent sizes (6 or 9)
  std::vector<int> keep_block_offsets_;        // tangent offset in H_p
  std::vector<double*> keep_block_addrs_;
  std::vector<Eigen::VectorXd> keep_block_data_;  // linearization point x0

  Eigen::MatrixXd linearized_jacobians_;
  Eigen::VectorXd linearized_residuals_;

 private:
  static int tangentSize(int ambient_size) noexcept {
    return (ambient_size == 7) ? 6 : ambient_size;
  }

  std::vector<std::unique_ptr<ResidualBlockInfo>> factors_;
  std::unordered_map<double*, int> param_block_size_;   // ambient size
  std::unordered_map<double*, int> param_block_idx_;    // tangent offset in H
  std::unordered_map<double*, Eigen::VectorXd> param_block_data_;
  std::unordered_map<double*, bool> drop_set_;
  bool valid_{false};
};

/**
 * @brief Dynamic Ceres CostFunction wrapping the Schur-complement marginalization prior.
 */
class MarginalizationFactor final : public ceres::CostFunction {
 public:
  explicit MarginalizationFactor(std::shared_ptr<const MarginalizationInfo> info);

  bool Evaluate(double const* const* parameters,
                double* residuals,
                double** jacobians) const override;

 private:
  std::shared_ptr<const MarginalizationInfo> info_;
};

}  // namespace vio::backend
