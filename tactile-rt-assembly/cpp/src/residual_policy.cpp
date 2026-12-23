#include "tactile_rt/residual_policy.hpp"

#include <cmath>
#include <cstdint>
#include <fstream>
#include <sstream>
#include <vector>

namespace tactile_rt {

namespace {

bool ExtractJsonNumberArray(const std::string& content,
                            const std::string& key,
                            std::vector<double>& out) {
  const std::string pattern = "\"" + key + "\"";
  const size_t key_pos = content.find(pattern);
  if (key_pos == std::string::npos) {
    return false;
  }
  const size_t open_bracket = content.find('[', key_pos + pattern.size());
  if (open_bracket == std::string::npos) {
    return false;
  }
  out.clear();
  size_t i = open_bracket + 1;
  int depth = 1;
  std::string token;
  while (i < content.size() && depth > 0) {
    const char c = content[i];
    if (c == '[') {
      ++depth;
    } else if (c == ']') {
      --depth;
      if (depth == 0) {
        if (!token.empty()) {
          out.push_back(std::stod(token));
          token.clear();
        }
        break;
      }
    } else if (c == ',' || c == ' ' || c == '\n' || c == '\r' || c == '\t') {
      if (!token.empty()) {
        out.push_back(std::stod(token));
        token.clear();
      }
    } else {
      token.push_back(c);
    }
    ++i;
  }
  return depth == 0 && !out.empty();
}

}  // namespace

ResidualMlpPolicy::ResidualMlpPolicy() {
  ResetToZero();
}

void ResidualMlpPolicy::ResetToZero() noexcept {
  obs_mean_.setZero();
  obs_inv_std_.setOnes();
  w0_.setZero();
  b0_.setZero();
  w1_.setZero();
  b1_.setZero();
  w2_.setZero();
  b2_.setZero();
  loaded_ = false;
}

bool ResidualMlpPolicy::LoadFromFile(const std::string& path) {
  if (path.size() >= 5 && path.substr(path.size() - 5) == ".json") {
    return LoadJson(path);
  }
  return LoadBinary(path);
}

bool ResidualMlpPolicy::LoadBinary(const std::string& path) {
  std::ifstream ifs(path, std::ios::binary);
  if (!ifs.is_open()) {
    return false;
  }
  char magic[4]{};
  ifs.read(magic, 4);
  if (!ifs || std::string(magic, 4) != "TRT1") {
    return false;
  }
  uint32_t dims[4]{};
  ifs.read(reinterpret_cast<char*>(dims), sizeof(dims));
  if (!ifs || dims[0] != kObsDim || dims[1] != kHidden1 || dims[2] != kHidden2 || dims[3] != kActDim) {
    return false;
  }

  auto read_vec = [&](auto& vec, size_t n) -> bool {
    std::vector<double> buf(n);
    ifs.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(n * sizeof(double)));
    if (!ifs) {
      return false;
    }
    for (size_t i = 0; i < n; ++i) {
      vec[static_cast<Eigen::Index>(i)] = buf[i];
    }
    return true;
  };

  auto read_mat = [&](auto& mat, size_t rows, size_t cols) -> bool {
    std::vector<double> buf(rows * cols);
    ifs.read(reinterpret_cast<char*>(buf.data()),
             static_cast<std::streamsize>(rows * cols * sizeof(double)));
    if (!ifs) {
      return false;
    }
    for (size_t r = 0; r < rows; ++r) {
      for (size_t c = 0; c < cols; ++c) {
        mat(static_cast<Eigen::Index>(r), static_cast<Eigen::Index>(c)) = buf[r * cols + c];
      }
    }
    return true;
  };

  if (!read_vec(obs_mean_, kObsDim) ||
      !read_vec(obs_inv_std_, kObsDim) ||
      !read_mat(w0_, kHidden1, kObsDim) ||
      !read_vec(b0_, kHidden1) ||
      !read_mat(w1_, kHidden2, kHidden1) ||
      !read_vec(b1_, kHidden2) ||
      !read_mat(w2_, kActDim, kHidden2) ||
      !read_vec(b2_, kActDim)) {
    ResetToZero();
    return false;
  }

  loaded_ = true;
  return true;
}

bool ResidualMlpPolicy::LoadJson(const std::string& path) {
  std::ifstream ifs(path);
  if (!ifs.is_open()) {
    return false;
  }
  std::ostringstream ss;
  ss << ifs.rdbuf();
  const std::string content = ss.str();

  std::vector<double> obs_mean_v, obs_inv_std_v, w0_v, b0_v, w1_v, b1_v, w2_v, b2_v;
  if (!ExtractJsonNumberArray(content, "obs_mean", obs_mean_v) ||
      !ExtractJsonNumberArray(content, "obs_inv_std", obs_inv_std_v) ||
      !ExtractJsonNumberArray(content, "w0", w0_v) ||
      !ExtractJsonNumberArray(content, "b0", b0_v) ||
      !ExtractJsonNumberArray(content, "w1", w1_v) ||
      !ExtractJsonNumberArray(content, "b1", b1_v) ||
      !ExtractJsonNumberArray(content, "w2", w2_v) ||
      !ExtractJsonNumberArray(content, "b2", b2_v)) {
    ResetToZero();
    return false;
  }

  if (obs_mean_v.size() != kObsDim || obs_inv_std_v.size() != kObsDim ||
      w0_v.size() != kHidden1 * kObsDim || b0_v.size() != kHidden1 ||
      w1_v.size() != kHidden2 * kHidden1 || b1_v.size() != kHidden2 ||
      w2_v.size() != kActDim * kHidden2 || b2_v.size() != kActDim) {
    ResetToZero();
    return false;
  }

  for (size_t i = 0; i < kObsDim; ++i) {
    obs_mean_[static_cast<Eigen::Index>(i)] = obs_mean_v[i];
    obs_inv_std_[static_cast<Eigen::Index>(i)] = obs_inv_std_v[i];
  }
  for (size_t r = 0; r < kHidden1; ++r) {
    b0_[static_cast<Eigen::Index>(r)] = b0_v[r];
    for (size_t c = 0; c < kObsDim; ++c) {
      w0_(static_cast<Eigen::Index>(r), static_cast<Eigen::Index>(c)) = w0_v[r * kObsDim + c];
    }
  }
  for (size_t r = 0; r < kHidden2; ++r) {
    b1_[static_cast<Eigen::Index>(r)] = b1_v[r];
    for (size_t c = 0; c < kHidden1; ++c) {
      w1_(static_cast<Eigen::Index>(r), static_cast<Eigen::Index>(c)) = w1_v[r * kHidden1 + c];
    }
  }
  for (size_t r = 0; r < kActDim; ++r) {
    b2_[static_cast<Eigen::Index>(r)] = b2_v[r];
    for (size_t c = 0; c < kHidden2; ++c) {
      w2_(static_cast<Eigen::Index>(r), static_cast<Eigen::Index>(c)) = w2_v[r * kHidden2 + c];
    }
  }

  loaded_ = true;
  return true;
}

ActionArray ResidualMlpPolicy::Infer(const ObservationArray& obs) const noexcept {
  ActionArray out{};
  if (!loaded_) {
    return out;
  }

  Eigen::Matrix<double, kObsDim, 1> x;
  for (size_t i = 0; i < kObsDim; ++i) {
    const double raw = obs[i];
    const double norm = (raw - obs_mean_[static_cast<Eigen::Index>(i)]) *
                        obs_inv_std_[static_cast<Eigen::Index>(i)];
    x[static_cast<Eigen::Index>(i)] = std::fmax(-10.0, std::fmin(10.0, norm));
  }

  Eigen::Matrix<double, kHidden1, 1> h1 = (w0_ * x + b0_).array().tanh();
  Eigen::Matrix<double, kHidden2, 1> h2 = (w1_ * h1 + b1_).array().tanh();
  Eigen::Matrix<double, kActDim, 1> y = (w2_ * h2 + b2_).array().tanh();

  for (size_t i = 0; i < kActDim; ++i) {
    out[i] = y[static_cast<Eigen::Index>(i)];
  }
  return out;
}

}  // namespace tactile_rt
