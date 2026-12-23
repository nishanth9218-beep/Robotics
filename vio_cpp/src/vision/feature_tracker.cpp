#include "vio/vision/feature_tracker.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <opencv2/calib3d.hpp>
#if CV_VERSION_MAJOR >= 5
#include <opencv2/features.hpp>
#endif
#include <opencv2/video/tracking.hpp>
#include <unordered_map>

namespace vio {

FeatureTracker::FeatureTracker(const CameraIntrinsics& cam,
                               const FeatureTrackerConfig& cfg)
    : cam_(cam), cfg_(cfg) {
  if (cfg_.use_clahe) {
    clahe_ = cv::createCLAHE(3.0, cv::Size(8, 8));
  }
  mask_ = cv::Mat(cam_.height, cam_.width, CV_8UC1, cv::Scalar(255));
  zero_distortion_ = (std::abs(cam_.k1) < 1e-12 && std::abs(cam_.k2) < 1e-12 &&
                      std::abs(cam_.p1) < 1e-12 && std::abs(cam_.p2) < 1e-12);

  prev_pts_.reserve(cfg_.max_features);
  curr_pts_.reserve(cfg_.max_features);
  prev_norm_pts_.reserve(cfg_.max_features);
  track_ids_.reserve(cfg_.max_features);
  track_counts_.reserve(cfg_.max_features);
  lk_status_.reserve(cfg_.max_features);
  fb_status_.reserve(cfg_.max_features);
  lk_err_.reserve(cfg_.max_features);
  fb_pts_.reserve(cfg_.max_features);
  new_pts_.reserve(cfg_.max_features);
}

bool FeatureTracker::inBorder(const cv::Point2f& pt, int margin) const noexcept {
  return pt.x >= static_cast<float>(margin) &&
         pt.y >= static_cast<float>(margin) &&
         pt.x < static_cast<float>(cam_.width - margin) &&
         pt.y < static_cast<float>(cam_.height - margin);
}

Eigen::Vector2d FeatureTracker::undistortPoint(const cv::Point2f& px) const noexcept {
  const double x0 = (static_cast<double>(px.x) - cam_.cx) / cam_.fx;
  const double y0 = (static_cast<double>(px.y) - cam_.cy) / cam_.fy;
  if (zero_distortion_) {
    return {x0, y0};
  }
  // Iterative undistortion (5 Gauss-Newton iterations, converges to < 1e-10 rad)
  double x = x0;
  double y = y0;
  for (int i = 0; i < 5; ++i) {
    const double r2 = x * x + y * y;
    const double r4 = r2 * r2;
    const double radial = 1.0 + cam_.k1 * r2 + cam_.k2 * r4;
    const double dx = 2.0 * cam_.p1 * x * y + cam_.p2 * (r2 + 2.0 * x * x);
    const double dy = cam_.p1 * (r2 + 2.0 * y * y) + 2.0 * cam_.p2 * x * y;
    x = (x0 - dx) / radial;
    y = (y0 - dy) / radial;
  }
  return {x, y};
}

double FeatureTracker::computeMedianParallax(
    const std::vector<cv::Point2f>& ref_pts,
    const std::vector<cv::Point2f>& curr_pts,
    const std::vector<std::uint64_t>& ref_ids,
    const std::vector<std::uint64_t>& curr_ids) const {
  if (ref_ids.empty() || curr_ids.empty()) {
    return 0.0;
  }
  std::unordered_map<std::uint64_t, cv::Point2f> ref_map;
  ref_map.reserve(ref_ids.size());
  for (std::size_t i = 0; i < ref_ids.size(); ++i) {
    ref_map.emplace(ref_ids[i], ref_pts[i]);
  }
  std::vector<double> displacements;
  displacements.reserve(curr_ids.size());
  for (std::size_t i = 0; i < curr_ids.size(); ++i) {
    auto it = ref_map.find(curr_ids[i]);
    if (it != ref_map.end()) {
      const double dx = curr_pts[i].x - it->second.x;
      const double dy = curr_pts[i].y - it->second.y;
      displacements.push_back(std::sqrt(dx * dx + dy * dy));
    }
  }
  if (displacements.size() < 8) {
    return cfg_.min_keyframe_parallax_px + 1.0;
  }
  const std::size_t mid = displacements.size() / 2;
  std::nth_element(displacements.begin(), displacements.begin() + static_cast<std::ptrdiff_t>(mid),
                   displacements.end());
  return displacements[mid];
}

FrontendOutput FeatureTracker::trackFrame(const CameraFrame& frame) {
  const auto t_start = std::chrono::steady_clock::now();

  FrontendOutput out;
  out.frame_id = frame.frame_id;
  out.timestamp_sec = frame.timestamp_sec;

  cv::Mat proc_img;
  if (cfg_.use_clahe && clahe_) {
    clahe_->apply(frame.gray_image, proc_img);
  } else {
    proc_img = frame.gray_image;
  }

  const cv::Size win_size(cfg_.lk_window_size, cfg_.lk_window_size);
  const cv::TermCriteria criteria(cv::TermCriteria::COUNT + cv::TermCriteria::EPS, 20, 0.03);

  cv::buildOpticalFlowPyramid(proc_img, curr_pyr_, win_size, cfg_.pyr_levels, true);

  curr_pts_.clear();
  std::vector<cv::Point2f> kept_prev_pts;
  std::vector<cv::Point2f> kept_curr_pts;
  std::vector<std::uint64_t> kept_ids;
  std::vector<int> kept_counts;

  if (has_prev_ && !prev_pts_.empty()) {
    cv::calcOpticalFlowPyrLK(prev_pyr_, curr_pyr_, prev_pts_, curr_pts_,
                             lk_status_, lk_err_, win_size, cfg_.pyr_levels, criteria);

    if (cfg_.forward_backward_check) {
      fb_pts_.clear();
      cv::calcOpticalFlowPyrLK(curr_pyr_, prev_pyr_, curr_pts_, fb_pts_,
                               fb_status_, lk_err_, win_size, cfg_.pyr_levels, criteria);
    }

    const float fb_thresh2 = static_cast<float>(cfg_.fb_max_error_px * cfg_.fb_max_error_px);
    kept_prev_pts.reserve(prev_pts_.size());
    kept_curr_pts.reserve(prev_pts_.size());
    kept_ids.reserve(prev_pts_.size());
    kept_counts.reserve(prev_pts_.size());

    for (std::size_t i = 0; i < prev_pts_.size(); ++i) {
      if (!lk_status_[i] || !inBorder(curr_pts_[i])) {
        continue;
      }
      if (cfg_.forward_backward_check) {
        if (!fb_status_[i]) {
          continue;
        }
        const float dx = prev_pts_[i].x - fb_pts_[i].x;
        const float dy = prev_pts_[i].y - fb_pts_[i].y;
        if (dx * dx + dy * dy > fb_thresh2) {
          continue;
        }
      }
      kept_prev_pts.push_back(prev_pts_[i]);
      kept_curr_pts.push_back(curr_pts_[i]);
      kept_ids.push_back(track_ids_[i]);
      kept_counts.push_back(track_counts_[i] + 1);
    }

    // Epipolar RANSAC outlier rejection when sufficient baseline/motion exists
    if (kept_curr_pts.size() >= 12) {
      double mean_disp = 0.0;
      for (std::size_t i = 0; i < kept_curr_pts.size(); ++i) {
        const double dx = kept_curr_pts[i].x - kept_prev_pts[i].x;
        const double dy = kept_curr_pts[i].y - kept_prev_pts[i].y;
        mean_disp += std::sqrt(dx * dx + dy * dy);
      }
      mean_disp /= static_cast<double>(kept_curr_pts.size());
      if (mean_disp > 1.5) {
        std::vector<uchar> inlier_mask;
        cv::findFundamentalMat(kept_prev_pts, kept_curr_pts, cv::FM_RANSAC,
                               cfg_.ransac_threshold_px, 0.99, inlier_mask);
        if (inlier_mask.size() == kept_curr_pts.size()) {
          std::size_t write = 0;
          for (std::size_t i = 0; i < kept_curr_pts.size(); ++i) {
            if (inlier_mask[i]) {
              kept_prev_pts[write] = kept_prev_pts[i];
              kept_curr_pts[write] = kept_curr_pts[i];
              kept_ids[write] = kept_ids[i];
              kept_counts[write] = kept_counts[i];
              ++write;
            }
          }
          kept_prev_pts.resize(write);
          kept_curr_pts.resize(write);
          kept_ids.resize(write);
          kept_counts.resize(write);
        }
      }
    }
  }

  // Decide keyframe based on parallax against last keyframe or low track count
  if (!has_prev_) {
    out.is_keyframe = true;
  } else {
    const double median_parallax =
        computeMedianParallax(kf_ref_pts_, kept_curr_pts, kf_ref_ids_, kept_ids);
    if (median_parallax >= cfg_.min_keyframe_parallax_px ||
        static_cast<int>(kept_curr_pts.size()) < cfg_.min_tracked_for_keyframe) {
      out.is_keyframe = true;
    }
  }

  // Replenish features in unoccupied spatial grid cells on keyframes (or when tracks drop low)
  if (!has_prev_ || out.is_keyframe ||
      static_cast<int>(kept_curr_pts.size()) < cfg_.max_features * 2 / 3) {
    if (mask_.rows != proc_img.rows || mask_.cols != proc_img.cols) {
      mask_ = cv::Mat(proc_img.rows, proc_img.cols, CV_8UC1, cv::Scalar(255));
    } else {
      mask_.setTo(255);
    }

    // Sort indices by longest track length so stable features keep priority in mask
    std::vector<std::size_t> order(kept_curr_pts.size());
    for (std::size_t i = 0; i < order.size(); ++i) {
      order[i] = i;
    }
    std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
      return kept_counts[a] > kept_counts[b];
    });

    for (std::size_t idx : order) {
      cv::circle(mask_, kept_curr_pts[idx], cfg_.min_feature_distance, cv::Scalar(0), -1);
    }

    const int needed = cfg_.max_features - static_cast<int>(kept_curr_pts.size());
    if (needed > 0) {
      new_pts_.clear();
      cv::goodFeaturesToTrack(proc_img, new_pts_, needed, 0.01,
                              cfg_.min_feature_distance, mask_, 3, false, 0.04);
      for (const auto& pt : new_pts_) {
        if (inBorder(pt)) {
          kept_curr_pts.push_back(pt);
          kept_ids.push_back(next_feature_id_++);
          kept_counts.push_back(1);
        }
      }
    }
  }

  // Build normalized observations & velocities
  const double dt = has_prev_ ? (frame.timestamp_sec - prev_time_sec_) : 0.0;
  std::unordered_map<std::uint64_t, Eigen::Vector2d> prev_norm_map;
  if (has_prev_ && dt > 1e-6) {
    prev_norm_map.reserve(track_ids_.size());
    for (std::size_t i = 0; i < track_ids_.size(); ++i) {
      prev_norm_map.emplace(track_ids_[i], prev_norm_pts_[i]);
    }
  }

  out.features.reserve(kept_curr_pts.size());
  prev_norm_pts_.clear();
  prev_norm_pts_.reserve(kept_curr_pts.size());

  for (std::size_t i = 0; i < kept_curr_pts.size(); ++i) {
    const Eigen::Vector2d norm = undistortPoint(kept_curr_pts[i]);
    prev_norm_pts_.push_back(norm);

    FeatureObservation obs;
    obs.feature_id = kept_ids[i];
    obs.pixel = {static_cast<double>(kept_curr_pts[i].x),
                 static_cast<double>(kept_curr_pts[i].y)};
    obs.norm_plane = norm;
    obs.track_length = kept_counts[i];
    if (has_prev_ && dt > 1e-6) {
      auto it = prev_norm_map.find(kept_ids[i]);
      if (it != prev_norm_map.end()) {
        obs.velocity = (norm - it->second) / dt;
      }
    }
    out.features.push_back(obs);
  }

  // Update previous state & swap pyramids without reallocation
  prev_pts_ = std::move(kept_curr_pts);
  track_ids_ = std::move(kept_ids);
  track_counts_ = std::move(kept_counts);
  prev_pyr_.swap(curr_pyr_);
  prev_time_sec_ = frame.timestamp_sec;
  has_prev_ = true;

  if (out.is_keyframe) {
    kf_ref_pts_ = prev_pts_;
    kf_ref_ids_ = track_ids_;
  }

  const auto t_end = std::chrono::steady_clock::now();
  out.track_time_ms =
      std::chrono::duration<double, std::milli>(t_end - t_start).count();
  return out;
}

}  // namespace vio
