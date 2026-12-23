#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <thread>

#include "test_common.hpp"

#include "vio/io/dataset_loader.hpp"
#include "vio/math/lie_groups.hpp"
#include "vio/pipeline/vio_pipeline.hpp"

int main() {
  vio::io::SyntheticConfig sc;
  sc.duration_sec = 4.0;
  sc.camera_fps = 60.0;
  sc.num_landmarks = 450;
  sc.add_sensor_noise = true;

  auto seq = vio::io::generateSyntheticSequence(sc);

  vio::backend::VioConfig vio_cfg;
  vio_cfg.camera = seq.camera;
  vio_cfg.imu_noise = seq.imu_noise;
  vio_cfg.R_bc = seq.R_bc;
  vio_cfg.t_bc = seq.t_bc;

  vio::FeatureTrackerConfig trk_cfg;
  trk_cfg.max_features = 140;
  trk_cfg.min_feature_distance = 24;
  trk_cfg.min_keyframe_parallax_px = 14.0;

  vio::VioPipeline pipeline(vio_cfg, trk_cfg);

  const auto& gt0 = seq.ground_truth.front();
  vio::NavState init_st;
  init_st.timestamp_sec = gt0.timestamp_sec;
  init_st.p = gt0.p;
  init_st.v = gt0.v;
  init_st.q = gt0.q;
  pipeline.setInitialState(init_st);

  pipeline.start();
  const auto t0 = std::chrono::steady_clock::now();

  std::size_t imu_idx = 0;
  for (auto& frame : seq.frames) {
    while (imu_idx < seq.imu_samples.size() &&
           seq.imu_samples[imu_idx].timestamp_sec <= frame.timestamp_sec + 1e-6) {
      while (!pipeline.pushImu(seq.imu_samples[imu_idx])) {
        std::this_thread::yield();
      }
      ++imu_idx;
    }
    pipeline.pushCameraFrame(std::move(frame), true);
  }

  pipeline.waitUntilIdle();
  const auto t1 = std::chrono::steady_clock::now();
  pipeline.stop();

  const double elapsed_sec = std::chrono::duration<double>(t1 - t0).count();
  const auto ests = pipeline.collectEstimates();
  VIO_CHECK(ests.size() == seq.frames.size());

  const double fps = static_cast<double>(ests.size()) / elapsed_sec;

  double sq_pos = 0.0;
  double sq_rot = 0.0;
  std::size_t matched = 0;
  for (std::size_t i = 0; i < ests.size(); ++i) {
    if (!ests[i].initialized) continue;
    const double pos_err = (ests[i].state.p - seq.ground_truth[i].p).norm();
    const double rot_err_deg =
        vio::math::logSO3((seq.ground_truth[i].q.conjugate() * ests[i].state.q).normalized()).norm() *
        (180.0 / M_PI);
    sq_pos += pos_err * pos_err;
    sq_rot += rot_err_deg * rot_err_deg;
    ++matched;
  }

  VIO_CHECK(matched > 100);
  const double ate_rmse = std::sqrt(sq_pos / static_cast<double>(matched));
  const double rot_rmse = std::sqrt(sq_rot / static_cast<double>(matched));

  std::cout << "[INFO] E2E VIO: " << fps << " FPS | ATE RMSE: " << ate_rmse
            << " m | Rot RMSE: " << rot_rmse << " deg\n";

  VIO_CHECK(fps >= 60.0);
  VIO_CHECK(ate_rmse < 0.05);
  VIO_CHECK(rot_rmse < 1.0);

  std::cout << "[PASS] test_pipeline_e2e\n";
  return 0;
}
