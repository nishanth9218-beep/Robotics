#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include <Eigen/Dense>

namespace locomotion {

using RowMajorMatrixXf = Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

struct TensorBlob {
  std::vector<uint32_t> shape;
  std::vector<float> data;
};

class WeightStore {
 public:
  bool load_from_file(const std::string& path);
  const TensorBlob* find(const std::string& name) const;
  bool has(const std::string& name) const;

 private:
  std::unordered_map<std::string, TensorBlob> tensors_;
};

class LinearLayer {
 public:
  void init_zero(int in_features, int out_features);
  bool load(const WeightStore& store, const std::string& prefix, int in_features, int out_features);

  // Zero-allocation forward pass: out must be pre-sized to out_features.
  void forward(const Eigen::Ref<const Eigen::VectorXf>& in,
               Eigen::Ref<Eigen::VectorXf> out,
               bool apply_elu = false) const;

  int in_features() const { return in_features_; }
  int out_features() const { return out_features_; }

 private:
  int in_features_ = 0;
  int out_features_ = 0;
  RowMajorMatrixXf weight_;  // (out, in)
  Eigen::VectorXf bias_;     // (out)
};

// Causal/valid 1D convolution matching PyTorch nn.Conv1d(in_ch, out_ch, k, stride=s, padding=0)
// Input layout: (in_ch, T_in) column-major or row-major? Let's match PyTorch: (in_ch, T_in) RowMajor!
class Conv1DLayer {
 public:
  void init_zero(int in_channels, int out_channels, int kernel_size, int stride, int t_in);
  bool load(const WeightStore& store, const std::string& prefix,
            int in_channels, int out_channels, int kernel_size, int stride, int t_in);

  // Zero-allocation forward pass using preallocated im2col scratch buffer.
  // in: (in_channels, t_in) RowMajor, out: (out_channels, t_out) RowMajor.
  void forward(const Eigen::Ref<const RowMajorMatrixXf>& in,
               Eigen::Ref<RowMajorMatrixXf> out,
               bool apply_elu = true) const;

  int t_out() const { return t_out_; }
  int out_channels() const { return out_channels_; }

 private:
  int in_channels_ = 0;
  int out_channels_ = 0;
  int kernel_size_ = 1;
  int stride_ = 1;
  int t_in_ = 0;
  int t_out_ = 0;
  RowMajorMatrixXf weight_flat_;       // (out_ch, in_ch * kernel_size)
  Eigen::VectorXf bias_;               // (out_ch)
  mutable RowMajorMatrixXf im2col_buf_; // (in_ch * kernel_size, t_out) preallocated scratch
};

inline float elu_scalar(float x) {
  return x >= 0.0f ? x : std::exp(x) - 1.0f;
}

}  // namespace locomotion
