#pragma once

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <string>
#include <vector>

#include "vio/common/types.hpp"

namespace vio::io {

struct GroundTruthPose {
  double timestamp_sec{0.0};
  Eigen::Vector3d p{Eigen::Vector3d::Zero()};
  Eigen::Vector3d v{Eigen::Vector3d::Zero()};
  Eigen::Quaterniond q{Eigen::Quaterniond::Identity()};
  Eigen::Vector3d ba{Eigen::Vector3d::Zero()};
  Eigen::Vector3d bg{Eigen::Vector3d::Zero()};
};

struct DatasetSequence {
  CameraIntrinsics camera;
  ImuNoiseParams imu_noise;
  Eigen::Matrix3d R_bc{Eigen::Matrix3d::Identity()};
  Eigen::Vector3d t_bc{Eigen::Vector3d::Zero()};

  std::vector<CameraFrame> frames;
  std::vector<ImuSample> imu_samples;
  std::vector<GroundTruthPose> ground_truth;
};

struct SyntheticConfig {
  double duration_sec{6.0};
  double camera_fps{60.0};
  double imu_hz{200.0};
  int width{640};
  int height{480};
  int num_landmarks{450};
  bool add_sensor_noise{true};
  std::uint32_t seed{42};
};

/**
 * @brief Generate a deterministic 6-DoF synthetic VIO dataset with:
 *   - Smooth figure-8 / Lissajous 3D flight trajectory with varying roll/pitch/yaw
 *   - 200 Hz IMU specific force + angular rate in body frame (with bias + white noise)
 *   - Textured 640x480 grayscale frames rendered via perspective projection of 3D patches
 */
DatasetSequence generateSyntheticSequence(const SyntheticConfig& cfg = {});

/**
 * @brief Load an EuRoC MAV dataset directory (mav0/cam0, mav0/imu0, optional state_groundtruth_estimate0).
 */
DatasetSequence loadEurocSequence(const std::string& mav0_dir, int max_frames = -1);

}  // namespace vio::io
