#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

#include "vio/io/dataset_loader.hpp"
#include "vio/math/lie_groups.hpp"
#include "vio/pipeline/vio_pipeline.hpp"

namespace {

double computePercentile(std::vector<double> values, double pct) {
  if (values.empty()) return 0.0;
  std::sort(values.begin(), values.end());
  const std::size_t idx =
      std::min(values.size() - 1,
               static_cast<std::size_t>(std::floor(pct * static_cast<double>(values.size() - 1))));
  return values[idx];
}

void evaluateTrajectoryMetrics(const std::vector<vio::OdometryEstimate>& ests,
                               const std::vector<vio::io::GroundTruthPose>& gt,
                               bool verbose) {
  if (ests.empty() || gt.empty()) {
    return;
  }

  double sq_pos_err = 0.0;
  double sq_rot_err_deg = 0.0;
  double max_pos_err = 0.0;
  std::size_t count = 0;

  std::size_t gt_idx = 0;
  for (const auto& est : ests) {
    if (!est.initialized) continue;
    while (gt_idx + 1 < gt.size() &&
           std::abs(gt[gt_idx + 1].timestamp_sec - est.state.timestamp_sec) <
               std::abs(gt[gt_idx].timestamp_sec - est.state.timestamp_sec)) {
      ++gt_idx;
    }
    if (std::abs(gt[gt_idx].timestamp_sec - est.state.timestamp_sec) > 0.03) {
      continue;
    }

    const double pos_err = (est.state.p - gt[gt_idx].p).norm();
    const Eigen::Quaterniond dq = (gt[gt_idx].q.conjugate() * est.state.q).normalized();
    const double rot_err_deg = vio::math::logSO3(dq).norm() * (180.0 / M_PI);

    sq_pos_err += pos_err * pos_err;
    sq_rot_err_deg += rot_err_deg * rot_err_deg;
    max_pos_err = std::max(max_pos_err, pos_err);
    if (verbose && (est.timing.ceres_solve_ms > 0.0 || count == 1 || count % 30 == 0)) {
      std::cout << std::fixed << std::setprecision(3)
                << "  [t=" << est.state.timestamp_sec << "s] pos_err=" << pos_err
                << "m rot_err=" << rot_err_deg << "deg feats=" << est.tracked_features
                << " lms=" << est.active_landmarks
                << " solve=" << est.timing.ceres_solve_ms << "ms"
                << " bg=(" << est.state.bg.transpose() << ")\n";
    }
    ++count;
  }

  if (count > 0) {
    const double ate_rmse = std::sqrt(sq_pos_err / static_cast<double>(count));
    const double rot_rmse = std::sqrt(sq_rot_err_deg / static_cast<double>(count));
    std::cout << "\n=== Trajectory Accuracy (" << count << " matched poses) ===\n"
              << std::fixed << std::setprecision(4)
              << "  ATE Position RMSE : " << ate_rmse << " m (max: " << max_pos_err << " m)\n"
              << "  Orientation RMSE  : " << rot_rmse << " deg\n";
  }
}

}  // namespace

int main(int argc, char** argv) {
  std::string euroc_dir;
  double duration_sec = 6.0;
  double camera_fps = 60.0;
  bool warm_start = true;
  bool verbose = false;
  int max_frames = -1;

  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--euroc" && i + 1 < argc) {
      euroc_dir = argv[++i];
    } else if (arg == "--duration" && i + 1 < argc) {
      duration_sec = std::stod(argv[++i]);
    } else if (arg == "--fps" && i + 1 < argc) {
      camera_fps = std::stod(argv[++i]);
    } else if (arg == "--max-frames" && i + 1 < argc) {
      max_frames = std::stoi(argv[++i]);
    } else if (arg == "--cold-start") {
      warm_start = false;
    } else if (arg == "--verbose") {
      verbose = true;
    } else if (arg == "--help") {
      std::cout << "Usage: vio_runner [--synthetic] [--duration SEC] [--fps HZ] [--cold-start] [--verbose]\n"
                << "                  [--euroc /path/to/mav0] [--max-frames N]\n";
      return 0;
    }
  }

  vio::io::DatasetSequence seq;
  if (!euroc_dir.empty()) {
    std::cout << "Loading EuRoC dataset from: " << euroc_dir << "\n";
    seq = vio::io::loadEurocSequence(euroc_dir, max_frames);
  } else {
    vio::io::SyntheticConfig sc;
    sc.duration_sec = duration_sec;
    sc.camera_fps = camera_fps;
    std::cout << "Generating synthetic 6-DoF VIO dataset (" << sc.duration_sec << "s @ "
              << sc.camera_fps << " FPS, " << sc.width << "x" << sc.height << ")...\n";
    seq = vio::io::generateSyntheticSequence(sc);
  }

  std::cout << "Loaded " << seq.frames.size() << " camera frames, "
            << seq.imu_samples.size() << " IMU samples.\n";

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

  if (warm_start && !seq.ground_truth.empty() && !seq.frames.empty()) {
    const double t0 = seq.frames.front().timestamp_sec;
    auto it = std::min_element(seq.ground_truth.begin(), seq.ground_truth.end(),
                               [t0](const auto& a, const auto& b) {
                                 return std::abs(a.timestamp_sec - t0) <
                                        std::abs(b.timestamp_sec - t0);
                               });
    vio::NavState init_st;
    init_st.timestamp_sec = t0;
    init_st.p = it->p;
    init_st.v = it->v;
    init_st.q = it->q;
    pipeline.setInitialState(init_st);
  }

  pipeline.start();
  const auto wall_start = std::chrono::steady_clock::now();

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
  const auto wall_end = std::chrono::steady_clock::now();
  pipeline.stop();

  const double wall_sec = std::chrono::duration<double>(wall_end - wall_start).count();
  const auto estimates = pipeline.collectEstimates();
  const double effective_fps = static_cast<double>(estimates.size()) / std::max(wall_sec, 1e-6);

  std::vector<double> fe_times, be_times, solve_times;
  int kf_count = 0;
  for (const auto& e : estimates) {
    fe_times.push_back(e.timing.frontend_track_ms);
    be_times.push_back(e.timing.total_backend_ms);
    if (e.timing.ceres_solve_ms > 0.0) {
      solve_times.push_back(e.timing.ceres_solve_ms);
      ++kf_count;
    }
  }

  const auto mean_of = [](const std::vector<double>& v) {
    return v.empty() ? 0.0 : std::accumulate(v.begin(), v.end(), 0.0) / static_cast<double>(v.size());
  };

  std::cout << "\n=== Real-Time Performance ===\n"
            << std::fixed << std::setprecision(2)
            << "  Processed Frames  : " << estimates.size() << " (Keyframes: " << kf_count << ")\n"
            << "  Wall Elapsed Time : " << wall_sec * 1000.0 << " ms\n"
            << "  Pipeline Speed    : " << effective_fps << " FPS\n"
            << "  Frontend KLT      : mean " << mean_of(fe_times)
            << " ms | p95 " << computePercentile(fe_times, 0.95) << " ms\n"
            << "  Backend All-Frame : mean " << mean_of(be_times)
            << " ms | p95 " << computePercentile(be_times, 0.95) << " ms\n"
            << "  Ceres Solve (KF)  : mean " << mean_of(solve_times)
            << " ms | p95 " << computePercentile(solve_times, 0.95) << " ms\n";

  evaluateTrajectoryMetrics(estimates, seq.ground_truth, verbose);
  return 0;
}
