#pragma once

#include <array>
#include <string>

#include "tactile_rt/types.hpp"

namespace tactile_rt {

/// Zero-allocation deterministic MLP inference engine (64 -> 64 -> 64 -> 6, tanh activations).
/// Weights are loaded once offline; Infer() executes with fixed-size stack/member Eigen buffers.
class ResidualMlpPolicy {
 public:
  static constexpr int kHidden1 = 64;
  static constexpr int kHidden2 = 64;

  ResidualMlpPolicy();

  /// Load weights from binary TRT1 format (.bin) or JSON format (.json).
  bool LoadFromFile(const std::string& path);

  /// Reset weights to zero output (safe pass-through classical impedance baseline).
  void ResetToZero() noexcept;

  /// Run deterministic forward pass in place. Allocation-free.
  [[nodiscard]] ActionArray Infer(const ObservationArray& obs) const noexcept;

  [[nodiscard]] bool is_loaded() const noexcept { return loaded_; }

 private:
  bool LoadBinary(const std::string& path);
  bool LoadJson(const std::string& path);

  Eigen::Matrix<double, kObsDim, 1> obs_mean_;
  Eigen::Matrix<double, kObsDim, 1> obs_inv_std_;

  Eigen::Matrix<double, kHidden1, kObsDim> w0_;
  Eigen::Matrix<double, kHidden1, 1> b0_;

  Eigen::Matrix<double, kHidden2, kHidden1> w1_;
  Eigen::Matrix<double, kHidden2, 1> b1_;

  Eigen::Matrix<double, kActDim, kHidden2> w2_;
  Eigen::Matrix<double, kActDim, 1> b2_;

  bool loaded_{false};
};

}  // namespace tactile_rt
