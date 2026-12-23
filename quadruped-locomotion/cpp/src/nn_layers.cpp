#include "locomotion/nn_layers.hpp"

#include <cmath>
#include <cstring>
#include <fstream>
#include <numeric>

namespace locomotion {

bool WeightStore::load_from_file(const std::string& path) {
  std::ifstream ifs(path, std::ios::binary);
  if (!ifs.is_open()) {
    return false;
  }

  char magic[4] = {};
  ifs.read(magic, 4);
  if (!ifs || std::memcmp(magic, "RMA1", 4) != 0) {
    return false;
  }

  uint32_t version = 0;
  uint32_t num_tensors = 0;
  ifs.read(reinterpret_cast<char*>(&version), sizeof(version));
  ifs.read(reinterpret_cast<char*>(&num_tensors), sizeof(num_tensors));
  if (!ifs || version != 1) {
    return false;
  }

  tensors_.clear();
  for (uint32_t i = 0; i < num_tensors; ++i) {
    uint32_t name_len = 0;
    ifs.read(reinterpret_cast<char*>(&name_len), sizeof(name_len));
    if (!ifs || name_len == 0 || name_len > 1024) {
      return false;
    }
    std::string name(name_len, '\0');
    ifs.read(name.data(), name_len);

    uint32_t ndim = 0;
    ifs.read(reinterpret_cast<char*>(&ndim), sizeof(ndim));
    if (!ifs || ndim == 0 || ndim > 8) {
      return false;
    }

    TensorBlob blob;
    blob.shape.resize(ndim);
    ifs.read(reinterpret_cast<char*>(blob.shape.data()), ndim * sizeof(uint32_t));
    if (!ifs) {
      return false;
    }

    size_t count = 1;
    for (uint32_t d : blob.shape) {
      count *= static_cast<size_t>(d);
    }
    blob.data.resize(count);
    ifs.read(reinterpret_cast<char*>(blob.data.data()),
             static_cast<std::streamsize>(count * sizeof(float)));
    if (!ifs) {
      return false;
    }

    tensors_.emplace(std::move(name), std::move(blob));
  }
  return true;
}

const TensorBlob* WeightStore::find(const std::string& name) const {
  auto it = tensors_.find(name);
  return it == tensors_.end() ? nullptr : &it->second;
}

bool WeightStore::has(const std::string& name) const {
  return tensors_.find(name) != tensors_.end();
}

void LinearLayer::init_zero(int in_features, int out_features) {
  in_features_ = in_features;
  out_features_ = out_features;
  weight_ = RowMajorMatrixXf::Zero(out_features, in_features);
  bias_ = Eigen::VectorXf::Zero(out_features);
}

bool LinearLayer::load(const WeightStore& store, const std::string& prefix,
                       int in_features, int out_features) {
  const TensorBlob* w = store.find(prefix + ".weight");
  const TensorBlob* b = store.find(prefix + ".bias");
  if (!w || !b) {
    return false;
  }
  if (w->shape.size() != 2 || static_cast<int>(w->shape[0]) != out_features ||
      static_cast<int>(w->shape[1]) != in_features) {
    return false;
  }
  if (b->shape.size() != 1 || static_cast<int>(b->shape[0]) != out_features) {
    return false;
  }

  in_features_ = in_features;
  out_features_ = out_features;
  weight_ = Eigen::Map<const RowMajorMatrixXf>(w->data.data(), out_features, in_features);
  bias_ = Eigen::Map<const Eigen::VectorXf>(b->data.data(), out_features);
  return true;
}

void LinearLayer::forward(const Eigen::Ref<const Eigen::VectorXf>& in,
                          Eigen::Ref<Eigen::VectorXf> out,
                          bool apply_elu) const {
  out.noalias() = weight_ * in + bias_;
  if (apply_elu) {
    out = out.unaryExpr([](float x) { return x >= 0.0f ? x : std::exp(x) - 1.0f; });
  }
}

void Conv1DLayer::init_zero(int in_channels, int out_channels, int kernel_size, int stride, int t_in) {
  in_channels_ = in_channels;
  out_channels_ = out_channels;
  kernel_size_ = kernel_size;
  stride_ = stride;
  t_in_ = t_in;
  t_out_ = (t_in - kernel_size) / stride + 1;
  weight_flat_ = RowMajorMatrixXf::Zero(out_channels, in_channels * kernel_size);
  bias_ = Eigen::VectorXf::Zero(out_channels);
  im2col_buf_ = RowMajorMatrixXf::Zero(in_channels * kernel_size, t_out_);
}

bool Conv1DLayer::load(const WeightStore& store, const std::string& prefix,
                       int in_channels, int out_channels, int kernel_size, int stride, int t_in) {
  const TensorBlob* w = store.find(prefix + ".weight");
  const TensorBlob* b = store.find(prefix + ".bias");
  if (!w || !b) {
    return false;
  }
  if (w->shape.size() != 3 || static_cast<int>(w->shape[0]) != out_channels ||
      static_cast<int>(w->shape[1]) != in_channels ||
      static_cast<int>(w->shape[2]) != kernel_size) {
    return false;
  }
  if (b->shape.size() != 1 || static_cast<int>(b->shape[0]) != out_channels) {
    return false;
  }

  init_zero(in_channels, out_channels, kernel_size, stride, t_in);
  // PyTorch Conv1d weight layout is (out_ch, in_ch, k) row-major, which matches
  // our flattened (out_ch, in_ch * k) when im2col rows are ordered (c * k + ki).
  weight_flat_ = Eigen::Map<const RowMajorMatrixXf>(
      w->data.data(), out_channels, in_channels * kernel_size);
  bias_ = Eigen::Map<const Eigen::VectorXf>(b->data.data(), out_channels);
  return true;
}

void Conv1DLayer::forward(const Eigen::Ref<const RowMajorMatrixXf>& in,
                          Eigen::Ref<RowMajorMatrixXf> out,
                          bool apply_elu) const {
  // Pack im2col_buf_: row = c * kernel_size + k, col = t_out_idx
  for (int c = 0; c < in_channels_; ++c) {
    const int base_row = c * kernel_size_;
    for (int k = 0; k < kernel_size_; ++k) {
      float* dst_row = im2col_buf_.row(base_row + k).data();
      const float* src_row = in.row(c).data();
      for (int t = 0; t < t_out_; ++t) {
        dst_row[t] = src_row[t * stride_ + k];
      }
    }
  }

  out.noalias() = weight_flat_ * im2col_buf_;
  out.colwise() += bias_;
  if (apply_elu) {
    out = out.unaryExpr([](float x) { return x >= 0.0f ? x : std::exp(x) - 1.0f; });
  }
}

}  // namespace locomotion
