#include "vio/pipeline/vio_pipeline.hpp"

#include <chrono>
#include <thread>

namespace vio {

VioPipeline::VioPipeline(const backend::VioConfig& vio_cfg,
                         const FeatureTrackerConfig& tracker_cfg)
    : vio_cfg_(vio_cfg),
      tracker_(vio_cfg.camera, tracker_cfg),
      backend_(vio_cfg) {}

VioPipeline::~VioPipeline() {
  stop();
}

void VioPipeline::setInitialState(const NavState& state) {
  backend_.setInitialState(state);
  std::lock_guard<std::mutex> lk(state_mutex_);
  latest_state_ = state;
}

void VioPipeline::setEstimateCallback(EstimateCallback cb) {
  std::lock_guard<std::mutex> lk(state_mutex_);
  callback_ = std::move(cb);
}

void VioPipeline::start() {
  if (running_.exchange(true)) {
    return;
  }
  stop_requested_.store(false, std::memory_order_release);
  frontend_thread_ = std::thread(&VioPipeline::frontendLoop, this);
  backend_thread_ = std::thread(&VioPipeline::backendLoop, this);
}

void VioPipeline::stop() {
  if (!running_.exchange(false)) {
    return;
  }
  stop_requested_.store(true, std::memory_order_release);
  if (frontend_thread_.joinable()) {
    frontend_thread_.join();
  }
  if (backend_thread_.joinable()) {
    backend_thread_.join();
  }
}

void VioPipeline::waitUntilIdle() {
  std::unique_lock<std::mutex> lk(wake_mutex_);
  idle_cv_.wait(lk, [&] {
    return frames_backend_done_.load(std::memory_order_acquire) >=
           frames_pushed_.load(std::memory_order_acquire);
  });
}

bool VioPipeline::pushImu(const ImuSample& sample) {
  return imu_queue_.tryPush(sample);
}

bool VioPipeline::pushCameraFrame(CameraFrame frame, bool block_if_full) {
  frames_pushed_.fetch_add(1, std::memory_order_release);
  while (!cam_queue_.tryPush(std::move(frame))) {
    if (!block_if_full || stop_requested_.load(std::memory_order_acquire)) {
      frames_pushed_.fetch_sub(1, std::memory_order_release);
      return false;
    }
    std::this_thread::yield();
  }
  return true;
}

std::vector<OdometryEstimate> VioPipeline::collectEstimates() {
  std::lock_guard<std::mutex> lk(state_mutex_);
  return estimates_;
}

NavState VioPipeline::latestState() const {
  std::lock_guard<std::mutex> lk(state_mutex_);
  return latest_state_;
}

void VioPipeline::drainImuQueue(std::deque<ImuSample>& local_imu_buf) {
  ImuSample sample;
  while (imu_queue_.tryPop(sample)) {
    local_imu_buf.push_back(sample);
  }
}

void VioPipeline::frontendLoop() {
  std::deque<ImuSample> local_imu_buf;
  CameraFrame frame;
  bool has_last_imu = false;
  ImuSample last_imu{};

  while (true) {
    drainImuQueue(local_imu_buf);

    if (cam_queue_.tryPop(frame)) {
      // Wait briefly if IMU stream hasn't caught up to frame timestamp during live/replay feed
      for (int spin = 0; spin < 200; ++spin) {
        drainImuQueue(local_imu_buf);
        if (!local_imu_buf.empty() &&
            local_imu_buf.back().timestamp_sec >= frame.timestamp_sec) {
          break;
        }
        std::this_thread::sleep_for(std::chrono::microseconds(50));
      }

      FrontendOutput out = tracker_.trackFrame(frame);
      if (has_last_imu) {
        out.imu_between_frames.push_back(last_imu);
      }

      while (!local_imu_buf.empty() &&
             local_imu_buf.front().timestamp_sec <= frame.timestamp_sec) {
        last_imu = local_imu_buf.front();
        has_last_imu = true;
        out.imu_between_frames.push_back(last_imu);
        local_imu_buf.pop_front();
      }

      // Linearly interpolate exact boundary IMU sample at frame.timestamp_sec
      if (has_last_imu && !local_imu_buf.empty() &&
          last_imu.timestamp_sec < frame.timestamp_sec &&
          local_imu_buf.front().timestamp_sec > frame.timestamp_sec) {
        const auto& next_imu = local_imu_buf.front();
        const double denom = next_imu.timestamp_sec - last_imu.timestamp_sec;
        const double alpha = (denom > 1e-9)
                                 ? (frame.timestamp_sec - last_imu.timestamp_sec) / denom
                                 : 0.0;
        ImuSample interp;
        interp.timestamp_sec = frame.timestamp_sec;
        interp.accel = (1.0 - alpha) * last_imu.accel + alpha * next_imu.accel;
        interp.gyro = (1.0 - alpha) * last_imu.gyro + alpha * next_imu.gyro;
        out.imu_between_frames.push_back(interp);
        last_imu = interp;
      }

      while (!frontend_to_backend_queue_.tryPush(std::move(out))) {
        if (stop_requested_.load(std::memory_order_acquire)) {
          return;
        }
        std::this_thread::yield();
      }
      frames_frontend_done_.fetch_add(1, std::memory_order_release);
      continue;
    }

    if (stop_requested_.load(std::memory_order_acquire) &&
        cam_queue_.emptyApprox()) {
      break;
    }
    std::this_thread::sleep_for(std::chrono::microseconds(100));
  }
}

void VioPipeline::backendLoop() {
  FrontendOutput pkt;
  while (true) {
    if (frontend_to_backend_queue_.tryPop(pkt)) {
      OdometryEstimate est = backend_.processFrame(pkt);
      EstimateCallback cb_copy;
      {
        std::lock_guard<std::mutex> lk(state_mutex_);
        latest_state_ = est.state;
        estimates_.push_back(est);
        cb_copy = callback_;
      }
      if (cb_copy) {
        cb_copy(est);
      }
      {
        std::lock_guard<std::mutex> wlk(wake_mutex_);
        frames_backend_done_.fetch_add(1, std::memory_order_release);
      }
      idle_cv_.notify_all();
      continue;
    }

    if (stop_requested_.load(std::memory_order_acquire) &&
        frontend_to_backend_queue_.emptyApprox() &&
        frames_backend_done_.load(std::memory_order_acquire) >=
            frames_frontend_done_.load(std::memory_order_acquire)) {
      break;
    }
    std::this_thread::sleep_for(std::chrono::microseconds(100));
  }
}

}  // namespace vio
