#include "vio/backend/marginalization.hpp"

#include <Eigen/Eigenvalues>
#include <algorithm>
#include <cmath>
#include <cstring>

#include "vio/math/lie_groups.hpp"

namespace vio::backend {

void ResidualBlockInfo::evaluate() {
  const int num_res = cost_function->num_residuals();
  const auto& block_sizes = cost_function->parameter_block_sizes();
  const std::size_t num_blocks = block_sizes.size();

  residuals.resize(num_res);
  jacobians.resize(num_blocks);
  std::vector<double*> raw_jacs(num_blocks);
  for (std::size_t i = 0; i < num_blocks; ++i) {
    jacobians[i].resize(num_res, block_sizes[i]);
    raw_jacs[i] = jacobians[i].data();
  }

  cost_function->Evaluate(parameter_blocks.data(), residuals.data(), raw_jacs.data());

  if (loss_function) {
    const double sq_norm = residuals.squaredNorm();
    double rho[3]{};
    loss_function->Evaluate(sq_norm, rho);
    const double sqrt_rho1 = std::sqrt(std::max(rho[1], 0.0));
    double alpha_sq_norm = 0.0;
    if (sq_norm > 1e-12) {
      const double d = 1.0 + 2.0 * rho[2] * sq_norm / std::max(rho[1], 1e-12);
      const double root = std::sqrt(std::max(d, 0.0));
      alpha_sq_norm = (1.0 - root) / sq_norm;
    }
    if (sq_norm > 1e-12 && std::abs(alpha_sq_norm) > 0.0) {
      const Eigen::VectorXd r_copy = residuals;
      for (std::size_t i = 0; i < num_blocks; ++i) {
        jacobians[i] = sqrt_rho1 * (jacobians[i] -
            alpha_sq_norm * r_copy * (r_copy.transpose() * jacobians[i]));
      }
    } else {
      for (std::size_t i = 0; i < num_blocks; ++i) {
        jacobians[i] *= sqrt_rho1;
      }
    }
    residuals *= sqrt_rho1;
  }
}

void MarginalizationInfo::addResidualBlock(std::unique_ptr<ResidualBlockInfo> block) {
  const auto& sizes = block->cost_function->parameter_block_sizes();
  for (std::size_t i = 0; i < block->parameter_blocks.size(); ++i) {
    double* addr = block->parameter_blocks[i];
    const int sz = sizes[i];
    param_block_size_[addr] = sz;
    if (param_block_data_.find(addr) == param_block_data_.end()) {
      Eigen::VectorXd data(sz);
      std::memcpy(data.data(), addr, static_cast<std::size_t>(sz) * sizeof(double));
      param_block_data_.emplace(addr, std::move(data));
    }
  }
  for (int drop_idx : block->drop_indices) {
    drop_set_[block->parameter_blocks[drop_idx]] = true;
  }
  factors_.push_back(std::move(block));
}

void MarginalizationInfo::marginalize() {
  valid_ = false;
  if (factors_.empty() || drop_set_.empty()) {
    return;
  }

  // Order marginalized (drop) blocks first, then kept blocks
  int pos = 0;
  for (const auto& [addr, is_drop] : drop_set_) {
    if (!is_drop) continue;
    param_block_idx_[addr] = pos;
    pos += tangentSize(param_block_size_.at(addr));
  }
  const int m = pos;  // Marginalized tangent dimension

  for (const auto& [addr, sz] : param_block_size_) {
    if (drop_set_.count(addr) && drop_set_.at(addr)) {
      continue;
    }
    param_block_idx_[addr] = pos;
    keep_block_sizes_.push_back(sz);
    const int lsz = tangentSize(sz);
    keep_block_local_sizes_.push_back(lsz);
    keep_block_offsets_.push_back(pos - m);
    keep_block_addrs_.push_back(addr);
    keep_block_data_.push_back(param_block_data_.at(addr));
    pos += lsz;
  }
  const int n = pos - m;  // Kept tangent dimension
  keep_block_size_sum_ = n;

  if (m == 0 || n == 0) {
    return;
  }

  Eigen::MatrixXd H = Eigen::MatrixXd::Zero(pos, pos);
  Eigen::VectorXd b = Eigen::VectorXd::Zero(pos);

  PoseManifold pose_manifold;

  for (auto& factor : factors_) {
    factor->evaluate();
    const auto& blocks = factor->parameter_blocks;
    const auto& sizes = factor->cost_function->parameter_block_sizes();
    const int num_res = factor->cost_function->num_residuals();

    // Convert ambient Jacobians to tangent-space Jacobians
    std::vector<Eigen::MatrixXd> tangent_jacs(blocks.size());
    for (std::size_t i = 0; i < blocks.size(); ++i) {
      if (sizes[i] == 7) {
        tangent_jacs[i].resize(num_res, 6);
        Eigen::Matrix<double, 7, 6, Eigen::RowMajor> plus_jac;
        pose_manifold.PlusJacobian(blocks[i], plus_jac.data());
        tangent_jacs[i].noalias() = factor->jacobians[i] * plus_jac;
      } else {
        tangent_jacs[i] = factor->jacobians[i];
      }
    }

    for (std::size_t i = 0; i < blocks.size(); ++i) {
      const int idx_i = param_block_idx_.at(blocks[i]);
      const int size_i = tangentSize(sizes[i]);
      const auto& Ji = tangent_jacs[i];
      b.segment(idx_i, size_i).noalias() += Ji.transpose() * factor->residuals;
      for (std::size_t j = i; j < blocks.size(); ++j) {
        const int idx_j = param_block_idx_.at(blocks[j]);
        const int size_j = tangentSize(sizes[j]);
        const auto& Jj = tangent_jacs[j];
        Eigen::MatrixXd H_ij = Ji.transpose() * Jj;
        H.block(idx_i, idx_j, size_i, size_j).noalias() += H_ij;
        if (i != j) {
          H.block(idx_j, idx_i, size_j, size_i).noalias() += H_ij.transpose();
        }
      }
    }
  }

  // Schur complement: H_rr - H_rm * H_mm^+ * H_mr
  Eigen::MatrixXd Hmm = 0.5 * (H.block(0, 0, m, m) + H.block(0, 0, m, m).transpose());
  Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es_mm(Hmm);
  Eigen::VectorXd inv_evals = Eigen::VectorXd::Zero(m);
  constexpr double kEigTol = 1e-8;
  for (int i = 0; i < m; ++i) {
    if (es_mm.eigenvalues()(i) > kEigTol) {
      inv_evals(i) = 1.0 / es_mm.eigenvalues()(i);
    }
  }
  const Eigen::MatrixXd Hmm_inv =
      es_mm.eigenvectors() * inv_evals.asDiagonal() * es_mm.eigenvectors().transpose();

  const Eigen::MatrixXd Hmr = H.block(0, m, m, n);
  const Eigen::MatrixXd Hrm = H.block(m, 0, n, m);
  const Eigen::MatrixXd Hrr = H.block(m, m, n, n);
  const Eigen::VectorXd bm = b.segment(0, m);
  const Eigen::VectorXd br = b.segment(m, n);

  Eigen::MatrixXd Hp = Hrr - Hrm * Hmm_inv * Hmr;
  Hp = 0.5 * (Hp + Hp.transpose());
  const Eigen::VectorXd bp = br - Hrm * Hmm_inv * bm;

  // Factorize Hp = Jp^T * Jp and bp = Jp^T * ep
  Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es_p(Hp);
  Eigen::VectorXd sqrt_evals = Eigen::VectorXd::Zero(n);
  Eigen::VectorXd inv_sqrt_evals = Eigen::VectorXd::Zero(n);
  for (int i = 0; i < n; ++i) {
    if (es_p.eigenvalues()(i) > kEigTol) {
      sqrt_evals(i) = std::sqrt(es_p.eigenvalues()(i));
      inv_sqrt_evals(i) = 1.0 / sqrt_evals(i);
    }
  }

  linearized_jacobians_ = sqrt_evals.asDiagonal() * es_p.eigenvectors().transpose();
  linearized_residuals_ = inv_sqrt_evals.asDiagonal() * es_p.eigenvectors().transpose() * bp;
  valid_ = true;
}

std::vector<double*> MarginalizationInfo::getKeptParameterBlocks(
    const std::unordered_map<double*, double*>& addr_remap) const {
  std::vector<double*> blocks;
  blocks.reserve(keep_block_addrs_.size());
  for (double* old_addr : keep_block_addrs_) {
    auto it = addr_remap.find(old_addr);
    blocks.push_back(it != addr_remap.end() ? it->second : old_addr);
  }
  return blocks;
}

MarginalizationFactor::MarginalizationFactor(std::shared_ptr<const MarginalizationInfo> info)
    : info_(std::move(info)) {
  set_num_residuals(info_->keep_block_size_sum_);
  for (int sz : info_->keep_block_sizes_) {
    mutable_parameter_block_sizes()->push_back(sz);
  }
}

bool MarginalizationFactor::Evaluate(double const* const* parameters,
                                     double* residuals,
                                     double** jacobians) const {
  const int n = info_->keep_block_size_sum_;
  Eigen::VectorXd dx(n);

  for (std::size_t i = 0; i < info_->keep_block_sizes_.size(); ++i) {
    const int sz = info_->keep_block_sizes_[i];
    const int lsz = info_->keep_block_local_sizes_[i];
    const int offset = info_->keep_block_offsets_[i];
    const Eigen::VectorXd& x0 = info_->keep_block_data_[i];

    if (sz == 7) {
      Eigen::Map<const Eigen::Vector3d> p(parameters[i]);
      Eigen::Map<const Eigen::Quaterniond> q_raw(parameters[i] + 3);
      const Eigen::Quaterniond q = q_raw.normalized();

      const Eigen::Vector3d p0 = x0.head<3>();
      const Eigen::Quaterniond q0 = Eigen::Quaterniond(x0(6), x0(3), x0(4), x0(5)).normalized();

      dx.segment<3>(offset) = p - p0;
      const Eigen::Quaterniond dq = (q0.conjugate() * q).normalized();
      dx.segment<3>(offset + 3) = math::logSO3(dq);
    } else {
      Eigen::Map<const Eigen::VectorXd> x(parameters[i], sz);
      dx.segment(offset, lsz) = x - x0;
    }
  }

  Eigen::Map<Eigen::VectorXd> res(residuals, n);
  res.noalias() = info_->linearized_residuals_ + info_->linearized_jacobians_ * dx;

  if (jacobians) {
    for (std::size_t i = 0; i < info_->keep_block_sizes_.size(); ++i) {
      if (!jacobians[i]) {
        continue;
      }
      const int sz = info_->keep_block_sizes_[i];
      const int lsz = info_->keep_block_local_sizes_[i];
      const int offset = info_->keep_block_offsets_[i];
      const Eigen::MatrixXd J_tangent = info_->linearized_jacobians_.middleCols(offset, lsz);

      if (sz == 7) {
        Eigen::Map<const Eigen::Quaterniond> q_raw(parameters[i] + 3);
        const Eigen::Quaterniond q = q_raw.normalized();
        Eigen::Map<Eigen::Matrix<double, Eigen::Dynamic, 7, Eigen::RowMajor>> J_amb(
            jacobians[i], n, 7);
        J_amb.leftCols<3>() = J_tangent.leftCols<3>();
        tangentToAmbientQuatJacobianDyn(q, J_tangent.rightCols<3>(), J_amb.rightCols<4>());
      } else {
        Eigen::Map<Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> J_amb(
            jacobians[i], n, sz);
        J_amb = J_tangent;
      }
    }
  }

  return true;
}

}  // namespace vio::backend
