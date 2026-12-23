#pragma once

#include <array>
#include <cstdint>
#include <Eigen/Core>
#include <Eigen/Geometry>
#include <opencv2/core/mat.hpp>
#include <vector>

namespace vio {

// Cache line size for avoiding false sharing in lock-free structures (64B on x86_64 and Apple Silicon L1/L2 coherency granules).
inline constexpr std::size_t kCacheLineSize = 64;

struct alignas(kCacheLineSize) ImuSample {
  double timestamp_sec{0.0};
  Eigen::Vector3d accel{Eigen::Vector3d::Zero()};  // m/s^2 in IMU body frame
  Eigen::Vector3d gyro{Eigen::Vector3d::Zero()};   // rad/s in IMU body frame
};

struct CameraIntrinsics {
  int width{640};
  int height{480};
  double fx{458.654};
  double fy{457.296};
  double cx{367.215};
  double cy{248.375};
  // Radial-tangential distortion (k1, k2, p1, p2)
  double k1{0.0};
  double k2{0.0};
  double p1{0.0};
  double p2{0.0};

  [[nodiscard]] Eigen::Vector2d project(const Eigen::Vector3d& p_cam) const noexcept {
    const double inv_z = 1.0 / p_cam.z();
    return {fx * p_cam.x() * inv_z + cx, fy * p_cam.y() * inv_z + cy};
  }

  [[nodiscard]] Eigen::Vector2d projectNormalized(const Eigen::Vector3d& p_cam) const noexcept {
    const double inv_z = 1.0 / p_cam.z();
    return {p_cam.x() * inv_z, p_cam.y() * inv_z};
  }

  [[nodiscard]] Eigen::Vector3d unprojectNormalized(const Eigen::Vector2d& uv) const noexcept {
    return {(uv.x() - cx) / fx, (uv.y() - cy) / fy, 1.0};
  }
};

struct ImuNoiseParams {
  double accel_noise_density{2.0e-3};     // m / (s^2 * sqrt(Hz))
  double gyro_noise_density{1.7e-4};      // rad / (s * sqrt(Hz))
  double accel_random_walk{3.0e-3};       // m / (s^3 * sqrt(Hz))
  double gyro_random_walk{1.9e-5};        // rad / (s^2 * sqrt(Hz))
  double gravity_magnitude{9.81};
};

struct CameraFrame {
  std::uint64_t frame_id{0};
  double timestamp_sec{0.0};
  cv::Mat gray_image;
};

struct FeatureObservation {
  std::uint64_t feature_id{0};
  Eigen::Vector2d pixel{Eigen::Vector2d::Zero()};
  Eigen::Vector2d norm_plane{Eigen::Vector2d::Zero()};  // Undistorted (x/z, y/z)
  Eigen::Vector2d velocity{Eigen::Vector2d::Zero()};    // Normalized plane velocity (rad/s)
  int track_length{1};
};

struct FrontendOutput {
  std::uint64_t frame_id{0};
  double timestamp_sec{0.0};
  bool is_keyframe{false};
  double track_time_ms{0.0};
  std::vector<FeatureObservation> features;
  std::vector<ImuSample> imu_between_frames;
};

struct alignas(kCacheLineSize) NavState {
  double timestamp_sec{0.0};
  Eigen::Vector3d p{Eigen::Vector3d::Zero()};                  // World <- Body position
  Eigen::Vector3d v{Eigen::Vector3d::Zero()};                  // World velocity
  Eigen::Quaterniond q{Eigen::Quaterniond::Identity()};        // R_WB
  Eigen::Vector3d ba{Eigen::Vector3d::Zero()};                 // Accel bias
  Eigen::Vector3d bg{Eigen::Vector3d::Zero()};                 // Gyro bias
};

struct TimingStats {
  double frontend_track_ms{0.0};
  double imu_preint_ms{0.0};
  double triangulation_ms{0.0};
  double ceres_solve_ms{0.0};
  double marginalization_ms{0.0};
  double total_backend_ms{0.0};
};

struct OdometryEstimate {
  std::uint64_t frame_id{0};
  NavState state;
  int tracked_features{0};
  int active_landmarks{0};
  bool initialized{false};
  TimingStats timing;
};

}  // namespace vio
