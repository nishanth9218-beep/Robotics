#pragma once

#include <atomic>
#include <condition_variable>
#include <deque>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

#include "vio/backend/sliding_window_vio.hpp"
#include "vio/common/spsc_queue.hpp"
#include "vio/common/types.hpp"
#include "vio/vision/feature_tracker.hpp"

namespace vio {

/**
 * @brief Multi-threaded real-time VIO pipeline:
 *   - Producer calls pushImu() / pushCameraFrame() (or feeds via SPSC queues)
 *   - Frontend thread: KLT pyramid tracking + RANSAC -> lock-free SpscQueue<FrontendOutput>
 *   - Backend thread: IMU preintegration + Ceres sliding-window BA + Schur marginalization
 */
class VioPipeline {
 public:
  using EstimateCallback = std::function<void(const OdometryEstimate&)>;

  VioPipeline(const backend::VioConfig& vio_cfg,
              const FeatureTrackerConfig& tracker_cfg = {});
  ~VioPipeline();

  VioPipeline(const VioPipeline&) = delete;
  VioPipeline& operator=(const VioPipeline&) = delete;

  void setInitialState(const NavState& state);
  void setEstimateCallback(EstimateCallback cb);

  void start();
  void stop();
  void waitUntilIdle();

  /**
   * @brief Push IMU sample (thread-safe via lock-free SpscQueue).
   */
  bool pushImu(const ImuSample& sample);

  /**
   * @brief Push camera frame into frontend SpscQueue.
   *        If queue is full (backpressure), drops oldest/returns false unless blocking=true.
   */
  bool pushCameraFrame(CameraFrame frame, bool block_if_full = true);

  [[nodiscard]] std::vector<OdometryEstimate> collectEstimates();
  [[nodiscard]] NavState latestState() const;

 private:
  void frontendLoop();
  void backendLoop();
  void drainImuQueue(std::deque<ImuSample>& local_imu_buf);

  backend::VioConfig vio_cfg_;
  FeatureTracker tracker_;
  backend::SlidingWindowVio backend_;

  SpscQueue<ImuSample, 4096> imu_queue_;
  SpscQueue<CameraFrame, 256> cam_queue_;
  SpscQueue<FrontendOutput, 256> frontend_to_backend_queue_;

  std::thread frontend_thread_;
  std::thread backend_thread_;

  std::atomic<bool> running_{false};
  std::atomic<bool> stop_requested_{false};
  std::atomic<std::uint64_t> frames_pushed_{0};
  std::atomic<std::uint64_t> frames_frontend_done_{0};
  std::atomic<std::uint64_t> frames_backend_done_{0};

  mutable std::mutex state_mutex_;
  NavState latest_state_;
  std::vector<OdometryEstimate> estimates_;
  EstimateCallback callback_;

  std::mutex wake_mutex_;
  std::condition_variable idle_cv_;
};

}  // namespace vio
