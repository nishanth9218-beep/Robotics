#pragma once

#include <array>
#include <cstdint>
#include <deque>
#include <Eigen/Core>
#include <Eigen/Geometry>
#include <memory>
#include <unordered_map>
#include <vector>

#include "vio/backend/marginalization.hpp"
#include "vio/common/types.hpp"
#include "vio/imu/preintegrator.hpp"

namespace vio::backend {

struct VioConfig {
  int window_size{8};
  int min_init_keyframes{5};
  int max_solver_iterations{6};
  double max_solver_time_sec{0.012};
  int solver_threads{2};
  double pixel_noise_sigma{1.5};
  double reproj_outlier_thresh_px{4.5};
  double min_triangulation_parallax_norm{0.015};

  Eigen::Matrix3d R_bc{Eigen::Matrix3d::Identity()};  // Camera -> Body rotation
  Eigen::Vector3d t_bc{Eigen::Vector3d::Zero()};      // Camera -> Body translation

  CameraIntrinsics camera;
  ImuNoiseParams imu_noise;
};

struct LandmarkTrack {
  std::uint64_t id{0};
  double inv_depth{0.2};  // 1 / depth (initialized to 5m default)
  bool initialized{false};
  bool outlier{false};
  int host_kf_idx{0};     // index in active window
  struct Obs {
    int kf_idx{0};
    Eigen::Vector2d norm_plane;
  };
  std::vector<Obs> observations;
};

struct KeyframeSlot {
  std::uint64_t frame_id{0};
  double timestamp_sec{0.0};
  // Ceres parameter blocks:
  // pose = [px, py, pz, qx, qy, qz, qw]
  // sb   = [vx, vy, vz, bax, bay, baz, bgx, bgy, bgz]
  std::array<double, 7> pose{};
  std::array<double, 9> sb{};
  ImuPreintegrator preint_from_prev;
  std::unordered_map<std::uint64_t, Eigen::Vector2d> features;  // id -> norm_plane
};

/**
 * @brief Tightly-coupled sliding-window Visual-Inertial Odometry backend using
 *        Ceres Solver with analytical Jacobians and Schur-complement marginalization.
 */
class SlidingWindowVio {
 public:
  explicit SlidingWindowVio(const VioConfig& cfg);

  /**
   * @brief Process a frontend packet (features + IMU samples since last frame).
   */
  OdometryEstimate processFrame(const FrontendOutput& input);

  /**
   * @brief Optionally set known initial state (for benchmark/warm-start modes).
   */
  void setInitialState(const NavState& state);

  [[nodiscard]] bool isInitialized() const noexcept { return initialized_; }
  [[nodiscard]] NavState currentState() const noexcept { return current_state_; }

 private:
  void propagateStateWithImu(NavState& state, const std::vector<ImuSample>& samples) const;
  void tryInitialize();
  int triangulateLandmarks();
  void solveSlidingWindow();
  void marginalizeOldest();
  void cullOutlierLandmarks();
  void syncStateFromLatestKeyframe();

  [[nodiscard]] NavState slotToNavState(const KeyframeSlot& slot) const noexcept;
  void navStateToSlot(const NavState& state, KeyframeSlot& slot) const noexcept;

  VioConfig cfg_;
  Eigen::Vector3d gravity_world_;
  Eigen::Matrix2d visual_sqrt_info_;

  bool initialized_{false};
  bool has_manual_init_{false};
  NavState current_state_;

  // Accumulates IMU samples between consecutive keyframes
  ImuPreintegrator pending_preint_;
  bool has_first_frame_{false};

  std::deque<std::unique_ptr<KeyframeSlot>> keyframes_;
  std::unordered_map<std::uint64_t, LandmarkTrack> landmarks_;
  std::shared_ptr<MarginalizationInfo> last_marg_info_;
};

}  // namespace vio::backend
