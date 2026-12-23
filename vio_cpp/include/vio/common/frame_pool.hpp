#pragma once

#include <cstddef>
#include <opencv2/core/mat.hpp>
#include <vector>

namespace vio {

/**
 * @brief Fixed-capacity pre-allocated cv::Mat pool to avoid dynamic heap churn
 *        during real-time 60+ FPS camera frame ingestion.
 */
class FramePool {
 public:
  FramePool(int width, int height, int cv_type, std::size_t pool_size)
      : width_(width), height_(height), cv_type_(cv_type) {
    buffers_.reserve(pool_size);
    for (std::size_t i = 0; i < pool_size; ++i) {
      buffers_.emplace_back(height_, width_, cv_type_);
    }
  }

  [[nodiscard]] cv::Mat& acquireNext() noexcept {
    cv::Mat& slot = buffers_[cursor_];
    cursor_ = (cursor_ + 1) % buffers_.size();
    return slot;
  }

  [[nodiscard]] int width() const noexcept { return width_; }
  [[nodiscard]] int height() const noexcept { return height_; }
  [[nodiscard]] std::size_t size() const noexcept { return buffers_.size(); }

 private:
  int width_;
  int height_;
  int cv_type_;
  std::size_t cursor_{0};
  std::vector<cv::Mat> buffers_;
};

}  // namespace vio
