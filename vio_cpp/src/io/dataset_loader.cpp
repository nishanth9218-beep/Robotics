#include "vio/io/dataset_loader.hpp"

#include <cmath>
#include <filesystem>
#include <fstream>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <random>
#include <sstream>
#include <stdexcept>

#include "vio/math/lie_groups.hpp"

namespace vio::io {

namespace {

struct TrajectorySample {
  Eigen::Vector3d p;
  Eigen::Vector3d v;
  Eigen::Vector3d a_world;
  Eigen::Quaterniond q;  // R_WB
  Eigen::Vector3d omega_body;
};

TrajectorySample evalLissajousTrajectory(double t) {
  // Smooth 6-DoF indoor drone figure-8 trajectory with non-zero excitation on all axes
  constexpr double ax = 1.6;
  constexpr double ay = 1.1;
  constexpr double az = 0.45;
  constexpr double wx = 0.85;
  constexpr double wy = 1.70;
  constexpr double wz = 1.15;

  TrajectorySample s;
  s.p = {ax * std::sin(wx * t),
         ay * std::sin(wy * t),
         1.4 + az * std::sin(wz * t)};

  s.v = {ax * wx * std::cos(wx * t),
         ay * wy * std::cos(wy * t),
         az * wz * std::cos(wz * t)};

  s.a_world = {-ax * wx * wx * std::sin(wx * t),
               -ay * wy * wy * std::sin(wy * t),
               -az * wz * wz * std::sin(wz * t)};

  // Smooth orientation: slight roll/pitch + yaw sweeping forward along trajectory
  auto evalEuler = [](double tau) -> Eigen::Vector3d {
    return {0.10 * std::sin(1.1 * tau),
            0.09 * std::cos(0.9 * tau),
            0.35 * std::sin(0.65 * tau)};
  };

  const Eigen::Vector3d e0 = evalEuler(t);
  const auto eulerToR = [](const Eigen::Vector3d& e) -> Eigen::Matrix3d {
    const Eigen::AngleAxisd rz(e.z(), Eigen::Vector3d::UnitZ());
    const Eigen::AngleAxisd ry(e.y(), Eigen::Vector3d::UnitY());
    const Eigen::AngleAxisd rx(e.x(), Eigen::Vector3d::UnitX());
    return (rz * ry * rx).toRotationMatrix();
  };

  const Eigen::Matrix3d R0 = eulerToR(e0);
  constexpr double eps = 1e-5;
  const Eigen::Matrix3d R_plus = eulerToR(evalEuler(t + eps));
  const Eigen::Matrix3d R_minus = eulerToR(evalEuler(t - eps));
  const Eigen::Matrix3d dR = R_minus.transpose() * R_plus;
  s.omega_body = math::logSO3(dR) / (2.0 * eps);
  s.q = Eigen::Quaterniond(R0).normalized();
  return s;
}

struct TexturedLandmark {
  Eigen::Vector3d p_world;
  uint8_t core_val;
  uint8_t ring_val;
  int half_size;
};

}  // namespace

DatasetSequence generateSyntheticSequence(const SyntheticConfig& cfg) {
  DatasetSequence seq;
  seq.camera.width = cfg.width;
  seq.camera.height = cfg.height;
  seq.camera.fx = 460.0;
  seq.camera.fy = 460.0;
  seq.camera.cx = cfg.width * 0.5;
  seq.camera.cy = cfg.height * 0.5;

  // Forward-looking camera mounted on drone body:
  // Body: X forward, Y left, Z up; Camera: Z forward, X right, Y down.
  seq.R_bc << 0.0, 0.0, 1.0,
             -1.0, 0.0, 0.0,
              0.0, -1.0, 0.0;
  seq.t_bc = {0.05, 0.0, 0.02};

  std::mt19937 rng(cfg.seed);
  std::uniform_real_distribution<double> dist_x(3.0, 9.5);
  std::uniform_real_distribution<double> dist_y(-5.5, 5.5);
  std::uniform_real_distribution<double> dist_z(-0.8, 3.8);
  std::uniform_int_distribution<int> dist_core(15, 70);
  std::uniform_int_distribution<int> dist_ring(190, 250);
  std::uniform_int_distribution<int> dist_sz(3, 5);

  std::vector<TexturedLandmark> landmarks;
  landmarks.reserve(cfg.num_landmarks);
  for (int i = 0; i < cfg.num_landmarks; ++i) {
    TexturedLandmark lm;
    lm.p_world = {dist_x(rng), dist_y(rng), dist_z(rng)};
    lm.core_val = static_cast<uint8_t>(dist_core(rng));
    lm.ring_val = static_cast<uint8_t>(dist_ring(rng));
    lm.half_size = dist_sz(rng);
    landmarks.push_back(lm);
  }

  std::normal_distribution<double> n_acc(0.0, cfg.add_sensor_noise ? seq.imu_noise.accel_noise_density * std::sqrt(cfg.imu_hz) : 0.0);
  std::normal_distribution<double> n_gyr(0.0, cfg.add_sensor_noise ? seq.imu_noise.gyro_noise_density * std::sqrt(cfg.imu_hz) : 0.0);
  std::normal_distribution<double> n_ba(0.0, cfg.add_sensor_noise ? seq.imu_noise.accel_random_walk / std::sqrt(cfg.imu_hz) : 0.0);
  std::normal_distribution<double> n_bg(0.0, cfg.add_sensor_noise ? seq.imu_noise.gyro_random_walk / std::sqrt(cfg.imu_hz) : 0.0);

  const Eigen::Vector3d gravity_world(0.0, 0.0, -seq.imu_noise.gravity_magnitude);
  Eigen::Vector3d ba = cfg.add_sensor_noise ? Eigen::Vector3d(0.03, -0.02, 0.04) : Eigen::Vector3d::Zero();
  Eigen::Vector3d bg = cfg.add_sensor_noise ? Eigen::Vector3d(-0.004, 0.005, -0.003) : Eigen::Vector3d::Zero();

  const double imu_dt = 1.0 / cfg.imu_hz;
  const int num_imu = static_cast<int>(std::ceil(cfg.duration_sec * cfg.imu_hz)) + 1;
  seq.imu_samples.reserve(num_imu);

  for (int i = 0; i < num_imu; ++i) {
    const double t = i * imu_dt;
    const TrajectorySample traj = evalLissajousTrajectory(t);
    const Eigen::Matrix3d R_wb = traj.q.toRotationMatrix();

    if (i > 0 && cfg.add_sensor_noise) {
      ba += Eigen::Vector3d(n_ba(rng), n_ba(rng), n_ba(rng));
      bg += Eigen::Vector3d(n_bg(rng), n_bg(rng), n_bg(rng));
    }

    ImuSample imu;
    imu.timestamp_sec = t;
    imu.accel = R_wb.transpose() * (traj.a_world - gravity_world) + ba +
                Eigen::Vector3d(n_acc(rng), n_acc(rng), n_acc(rng));
    imu.gyro = traj.omega_body + bg +
               Eigen::Vector3d(n_gyr(rng), n_gyr(rng), n_gyr(rng));
    seq.imu_samples.push_back(imu);
  }

  // Render camera frames with sharp high-contrast textured patches for KLT tracking
  const double cam_dt = 1.0 / cfg.camera_fps;
  const int num_frames = static_cast<int>(std::floor(cfg.duration_sec * cfg.camera_fps)) + 1;
  seq.frames.reserve(num_frames);
  seq.ground_truth.reserve(num_frames);

  // Pre-render subtle deterministic background texture once
  cv::Mat bg_pattern(cfg.height, cfg.width, CV_8UC1);
  for (int r = 0; r < cfg.height; ++r) {
    auto* row_ptr = bg_pattern.ptr<uint8_t>(r);
    for (int c = 0; c < cfg.width; ++c) {
      const int v = 120 + static_cast<int>(18.0 * std::sin(0.05 * c) * std::cos(0.05 * r));
      row_ptr[c] = static_cast<uint8_t>(std::clamp(v, 80, 160));
    }
  }

  for (int f = 0; f < num_frames; ++f) {
    const double t = f * cam_dt;
    const TrajectorySample traj = evalLissajousTrajectory(t);
    const Eigen::Matrix3d R_wb = traj.q.toRotationMatrix();
    const Eigen::Matrix3d R_wc = R_wb * seq.R_bc;
    const Eigen::Vector3d t_wc = R_wb * seq.t_bc + traj.p;

    GroundTruthPose gt;
    gt.timestamp_sec = t;
    gt.p = traj.p;
    gt.v = traj.v;
    gt.q = traj.q;
    seq.ground_truth.push_back(gt);

    cv::Mat img = bg_pattern.clone();
    for (const auto& lm : landmarks) {
      const Eigen::Vector3d p_c = R_wc.transpose() * (lm.p_world - t_wc);
      if (p_c.z() <= 0.5 || p_c.z() > 25.0) {
        continue;
      }
      const Eigen::Vector2d uv = seq.camera.project(p_c);
      const int u = static_cast<int>(std::lround(uv.x()));
      const int v = static_cast<int>(std::lround(uv.y()));
      const int hs = lm.half_size + 2;
      if (u < hs || u >= cfg.width - hs || v < hs || v >= cfg.height - hs) {
        continue;
      }
      // Checker-style high-contrast corner patch (ideal for Shi-Tomasi / KLT)
      cv::rectangle(img, cv::Rect(u - hs, v - hs, 2 * hs + 1, 2 * hs + 1),
                    cv::Scalar(lm.ring_val), cv::FILLED);
      cv::rectangle(img, cv::Rect(u - lm.half_size, v - lm.half_size, lm.half_size, lm.half_size),
                    cv::Scalar(lm.core_val), cv::FILLED);
      cv::rectangle(img, cv::Rect(u, v, lm.half_size, lm.half_size),
                    cv::Scalar(lm.core_val), cv::FILLED);
    }

    CameraFrame frame;
    frame.frame_id = static_cast<std::uint64_t>(f);
    frame.timestamp_sec = t;
    frame.gray_image = std::move(img);
    seq.frames.push_back(std::move(frame));
  }

  return seq;
}

DatasetSequence loadEurocSequence(const std::string& mav0_dir, int max_frames) {
  namespace fs = std::filesystem;
  DatasetSequence seq;
  // Standard EuRoC VI-Sensor cam0 intrinsics (can be overridden if sensor.yaml parsed)
  seq.camera.width = 752;
  seq.camera.height = 480;
  seq.camera.fx = 458.654;
  seq.camera.fy = 457.296;
  seq.camera.cx = 367.215;
  seq.camera.cy = 248.375;
  seq.camera.k1 = -0.28340811;
  seq.camera.k2 = 0.07395907;
  seq.camera.p1 = 0.00019359;
  seq.camera.p2 = 1.76187114e-05;

  // Standard EuRoC cam0 T_BS
  seq.R_bc << 0.0148655429818, -0.999880929698, 0.00414029679422,
              0.999557249008,   0.0149672133247, 0.025715529948,
             -0.0257744366974,  0.00375618835797, 0.999660727178;
  seq.t_bc << -0.0216401454975, -0.064676986768, 0.00981073058949;

  const fs::path base(mav0_dir);
  const fs::path imu_csv = base / "imu0" / "data.csv";
  const fs::path cam_csv = base / "cam0" / "data.csv";

  if (!fs::exists(imu_csv) || !fs::exists(cam_csv)) {
    throw std::runtime_error("EuRoC directory missing imu0/data.csv or cam0/data.csv: " + mav0_dir);
  }

  // Parse IMU CSV
  {
    std::ifstream ifs(imu_csv);
    std::string line;
    std::getline(ifs, line);  // header
    while (std::getline(ifs, line)) {
      if (line.empty() || line[0] == '#') continue;
      std::stringstream ss(line);
      std::string tok;
      std::vector<double> vals;
      while (std::getline(ss, tok, ',')) {
        vals.push_back(std::stod(tok));
      }
      if (vals.size() >= 7) {
        ImuSample s;
        s.timestamp_sec = vals[0] * 1e-9;
        s.gyro = {vals[1], vals[2], vals[3]};
        s.accel = {vals[4], vals[5], vals[6]};
        seq.imu_samples.push_back(s);
      }
    }
  }

  // Parse Cam0 CSV
  {
    std::ifstream ifs(cam_csv);
    std::string line;
    std::getline(ifs, line);  // header
    std::uint64_t id = 0;
    while (std::getline(ifs, line)) {
      if (line.empty() || line[0] == '#') continue;
      std::stringstream ss(line);
      std::string ts_str, fname;
      if (!std::getline(ss, ts_str, ',') || !std::getline(ss, fname, ',')) {
        continue;
      }
      // Trim CR/spaces
      while (!fname.empty() && (fname.back() == '\r' || fname.back() == ' ')) {
        fname.pop_back();
      }
      const fs::path img_path = base / "cam0" / "data" / fname;
      cv::Mat gray = cv::imread(img_path.string(), cv::IMREAD_GRAYSCALE);
      if (gray.empty()) {
        continue;
      }
      CameraFrame f;
      f.frame_id = id++;
      f.timestamp_sec = std::stod(ts_str) * 1e-9;
      f.gray_image = std::move(gray);
      seq.frames.push_back(std::move(f));
      if (max_frames > 0 && static_cast<int>(seq.frames.size()) >= max_frames) {
        break;
      }
    }
  }

  // Optional ground truth
  const fs::path gt_csv = base / "state_groundtruth_estimate0" / "data.csv";
  if (fs::exists(gt_csv)) {
    std::ifstream ifs(gt_csv);
    std::string line;
    std::getline(ifs, line);
    while (std::getline(ifs, line)) {
      if (line.empty() || line[0] == '#') continue;
      std::stringstream ss(line);
      std::string tok;
      std::vector<double> v;
      while (std::getline(ss, tok, ',')) {
        v.push_back(std::stod(tok));
      }
      if (v.size() >= 11) {
        GroundTruthPose gt;
        gt.timestamp_sec = v[0] * 1e-9;
        gt.p = {v[1], v[2], v[3]};
        gt.q = Eigen::Quaterniond(v[4], v[5], v[6], v[7]).normalized();
        gt.v = {v[8], v[9], v[10]};
        seq.ground_truth.push_back(gt);
      }
    }
  }

  return seq;
}

}  // namespace vio::io
