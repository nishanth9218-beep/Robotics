#pragma once

#include <cstdint>
#include <opencv2/core/mat.hpp>
#include <opencv2/imgproc.hpp>
#include <vector>

#include "vio/common/types.hpp"

namespace vio {

struct FeatureTrackerConfig {
  int max_features{150};
  int min_feature_distance{24};
  int pyr_levels{3};
  int lk_window_size{21};
  double ransac_threshold_px{1.5};
  double min_keyframe_parallax_px{12.0};
  int min_tracked_for_keyframe{65};
  bool use_clahe{false};
  bool forward_backward_check{true};
  double fb_max_error_px{1.5};
};

/**
 * @brief High-speed sparse KLT feature tracker with cached image pyramids,
 *        forward-backward verification, grid-masked GFTT replenishment, and
 *        epipolar RANSAC outlier rejection.
 */
class FeatureTracker {
 public:
  explicit FeatureTracker(const CameraIntrinsics& cam,
                          const FeatureTrackerConfig& cfg = {});

  /**
   * @brief Process a new grayscale frame and output tracked + newly detected features.
   *        Thread-safe as long as called sequentially from the Frontend thread.
   */
  FrontendOutput trackFrame(const CameraFrame& frame);

  [[nodiscard]] int activeFeatureCount() const noexcept {
    return static_cast<int>(prev_pts_.size());
  }

 private:
  [[nodiscard]] Eigen::Vector2d undistortPoint(const cv::Point2f& px) const noexcept;
  [[nodiscard]] bool inBorder(const cv::Point2f& pt, int margin = 4) const noexcept;
  double computeMedianParallax(const std::vector<cv::Point2f>& ref_pts,
                               const std::vector<cv::Point2f>& curr_pts,
                               const std::vector<std::uint64_t>& ref_ids,
                               const std::vector<std::uint64_t>& curr_ids) const;

  CameraIntrinsics cam_;
  FeatureTrackerConfig cfg_;
  cv::Ptr<cv::CLAHE> clahe_;

  bool has_prev_{false};
  double prev_time_sec_{0.0};
  cv::Mat prev_img_;
  cv::Mat mask_;
  std::vector<cv::Mat> prev_pyr_;
  std::vector<cv::Mat> curr_pyr_;

  std::vector<cv::Point2f> prev_pts_;
  std::vector<cv::Point2f> curr_pts_;
  std::vector<Eigen::Vector2d> prev_norm_pts_;
  std::vector<std::uint64_t> track_ids_;
  std::vector<int> track_counts_;

  // Keyframe reference for parallax-based keyframe selection
  std::vector<cv::Point2f> kf_ref_pts_;
  std::vector<std::uint64_t> kf_ref_ids_;

  // Scratch buffers reused across frames to minimize heap allocations
  std::vector<uchar> lk_status_;
  std::vector<uchar> fb_status_;
  std::vector<float> lk_err_;
  std::vector<cv::Point2f> fb_pts_;
  std::vector<cv::Point2f> new_pts_;

  std::uint64_t next_feature_id_{1};
  bool zero_distortion_{true};
};

}  // namespace vio
