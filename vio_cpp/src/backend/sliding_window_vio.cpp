#include "vio/backend/sliding_window_vio.hpp"

#include <Eigen/SVD>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <opencv2/calib3d.hpp>
#include <unordered_set>

#include "vio/math/lie_groups.hpp"

namespace vio::backend {

SlidingWindowVio::SlidingWindowVio(const VioConfig& cfg)
    : cfg_(cfg),
      gravity_world_(0.0, 0.0, -cfg.imu_noise.gravity_magnitude),
      pending_preint_(cfg.imu_noise, Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero()) {
  const double focal = 0.5 * (cfg_.camera.fx + cfg_.camera.fy);
  const double info_scale = focal / std::max(cfg_.pixel_noise_sigma, 0.1);
  visual_sqrt_info_ = info_scale * Eigen::Matrix2d::Identity();
}

void SlidingWindowVio::setInitialState(const NavState& state) {
  current_state_ = state;
  has_manual_init_ = true;
}

NavState SlidingWindowVio::slotToNavState(const KeyframeSlot& slot) const noexcept {
  NavState st;
  st.timestamp_sec = slot.timestamp_sec;
  st.p = Eigen::Map<const Eigen::Vector3d>(slot.pose.data());
  st.q = Eigen::Map<const Eigen::Quaterniond>(slot.pose.data() + 3).normalized();
  st.v = Eigen::Map<const Eigen::Vector3d>(slot.sb.data());
  st.ba = Eigen::Map<const Eigen::Vector3d>(slot.sb.data() + 3);
  st.bg = Eigen::Map<const Eigen::Vector3d>(slot.sb.data() + 6);
  return st;
}

void SlidingWindowVio::navStateToSlot(const NavState& state, KeyframeSlot& slot) const noexcept {
  slot.timestamp_sec = state.timestamp_sec;
  Eigen::Map<Eigen::Vector3d>(slot.pose.data()) = state.p;
  const Eigen::Quaterniond q = state.q.normalized();
  Eigen::Map<Eigen::Quaterniond>(slot.pose.data() + 3) = q;
  Eigen::Map<Eigen::Vector3d>(slot.sb.data()) = state.v;
  Eigen::Map<Eigen::Vector3d>(slot.sb.data() + 3) = state.ba;
  Eigen::Map<Eigen::Vector3d>(slot.sb.data() + 6) = state.bg;
}

void SlidingWindowVio::propagateStateWithImu(
    NavState& state, const std::vector<ImuSample>& samples) const {
  if (samples.empty()) {
    return;
  }
  for (std::size_t i = 0; i < samples.size(); ++i) {
    const double t_curr = samples[i].timestamp_sec;
    const double dt = t_curr - state.timestamp_sec;
    if (dt <= 1e-7 || dt > 0.5) {
      if (t_curr > state.timestamp_sec) {
        state.timestamp_sec = t_curr;
      }
      continue;
    }

    const ImuSample& s_curr = samples[i];
    const ImuSample& s_prev = (i > 0) ? samples[i - 1] : s_curr;
    const Eigen::Vector3d w_mid = 0.5 * ((s_prev.gyro - state.bg) + (s_curr.gyro - state.bg));
    const Eigen::Matrix3d R0 = state.q.normalized().toRotationMatrix();
    const Eigen::Matrix3d R1 = R0 * math::expSO3(w_mid * dt);

    const Eigen::Vector3d a0 = R0 * (s_prev.accel - state.ba) + gravity_world_;
    const Eigen::Vector3d a1 = R1 * (s_curr.accel - state.ba) + gravity_world_;
    const Eigen::Vector3d a_mid = 0.5 * (a0 + a1);

    state.p += state.v * dt + 0.5 * a_mid * dt * dt;
    state.v += a_mid * dt;
    state.q = Eigen::Quaterniond(R1).normalized();
    state.timestamp_sec = t_curr;
  }
}

OdometryEstimate SlidingWindowVio::processFrame(const FrontendOutput& input) {
  const auto t_backend_start = std::chrono::steady_clock::now();
  OdometryEstimate est;
  est.frame_id = input.frame_id;
  est.tracked_features = static_cast<int>(input.features.size());
  est.timing.frontend_track_ms = input.track_time_ms;

  // 1. Preintegrate IMU samples between last frame and current frame
  const auto t_preint_start = std::chrono::steady_clock::now();
  if (!has_first_frame_) {
    has_first_frame_ = true;
    if (!has_manual_init_) {
      current_state_.timestamp_sec = input.timestamp_sec;
      if (!input.imu_between_frames.empty()) {
        Eigen::Vector3d avg_acc = Eigen::Vector3d::Zero();
        for (const auto& s : input.imu_between_frames) {
          avg_acc += s.accel;
        }
        avg_acc /= static_cast<double>(input.imu_between_frames.size());
        if (avg_acc.norm() > 1.0) {
          current_state_.q = Eigen::Quaterniond(math::gravityAlignedRotation(avg_acc)).normalized();
        }
      }
    } else {
      current_state_.timestamp_sec = input.timestamp_sec;
    }
    pending_preint_.reset(current_state_.ba, current_state_.bg);
    if (!input.imu_between_frames.empty()) {
      pending_preint_.pushSample(input.imu_between_frames.back());
    }
  } else {
    pending_preint_.integrateSamples(input.imu_between_frames);
    propagateStateWithImu(current_state_, input.imu_between_frames);
    current_state_.timestamp_sec = input.timestamp_sec;
  }
  const auto t_preint_end = std::chrono::steady_clock::now();
  est.timing.imu_preint_ms =
      std::chrono::duration<double, std::milli>(t_preint_end - t_preint_start).count();

  // If not a keyframe and already initialized, return high-rate IMU-propagated state immediately
  if (!input.is_keyframe && initialized_) {
    est.state = current_state_;
    est.initialized = true;
    est.active_landmarks = static_cast<int>(landmarks_.size());
    const auto t_end = std::chrono::steady_clock::now();
    est.timing.total_backend_ms =
        std::chrono::duration<double, std::milli>(t_end - t_backend_start).count();
    return est;
  }

  // Only create keyframe if frontend requested one OR we are still initializing
  if (input.is_keyframe || !initialized_) {
    auto slot = std::make_unique<KeyframeSlot>();
    slot->frame_id = input.frame_id;
    slot->timestamp_sec = input.timestamp_sec;
    navStateToSlot(current_state_, *slot);
    if (!keyframes_.empty()) {
      slot->preint_from_prev = pending_preint_;
    }
    slot->features.reserve(input.features.size());
    for (const auto& feat : input.features) {
      slot->features.emplace(feat.feature_id, feat.norm_plane);
    }

    const int new_kf_idx = static_cast<int>(keyframes_.size());
    keyframes_.push_back(std::move(slot));
    pending_preint_.reset(current_state_.ba, current_state_.bg);
    if (!input.imu_between_frames.empty()) {
      pending_preint_.pushSample(input.imu_between_frames.back());
    }

    // Register landmark observations in the new keyframe
    for (const auto& feat : input.features) {
      auto& lm = landmarks_[feat.feature_id];
      if (lm.observations.empty()) {
        lm.id = feat.feature_id;
        lm.host_kf_idx = new_kf_idx;
      }
      lm.observations.push_back({new_kf_idx, feat.norm_plane});
    }

    // Initialize or run sliding-window optimization
    if (!initialized_) {
      tryInitialize();
    }

    if (initialized_) {
      const auto t_tri_start = std::chrono::steady_clock::now();
      triangulateLandmarks();
      const auto t_tri_end = std::chrono::steady_clock::now();
      est.timing.triangulation_ms =
          std::chrono::duration<double, std::milli>(t_tri_end - t_tri_start).count();

      const auto t_solve_start = std::chrono::steady_clock::now();
      solveSlidingWindow();
      const auto t_solve_end = std::chrono::steady_clock::now();
      est.timing.ceres_solve_ms =
          std::chrono::duration<double, std::milli>(t_solve_end - t_solve_start).count();

      cullOutlierLandmarks();
      syncStateFromLatestKeyframe();

      if (static_cast<int>(keyframes_.size()) > cfg_.window_size) {
        const auto t_marg_start = std::chrono::steady_clock::now();
        marginalizeOldest();
        const auto t_marg_end = std::chrono::steady_clock::now();
        est.timing.marginalization_ms =
            std::chrono::duration<double, std::milli>(t_marg_end - t_marg_start).count();
      }
    }
  }

  est.state = current_state_;
  est.initialized = initialized_;
  est.active_landmarks = static_cast<int>(landmarks_.size());
  const auto t_backend_end = std::chrono::steady_clock::now();
  est.timing.total_backend_ms =
      std::chrono::duration<double, std::milli>(t_backend_end - t_backend_start).count();
  return est;
}

void SlidingWindowVio::tryInitialize() {
  if (static_cast<int>(keyframes_.size()) < cfg_.min_init_keyframes) {
    return;
  }

  // If manual initial state wasn't given, estimate gravity orientation from earliest preintegrator
  if (!has_manual_init_ && keyframes_.size() >= 2) {
    // Check average specific force direction from the first preintegration interval if slow
    const auto& samples = keyframes_[1]->preint_from_prev.rawSamples();
    if (!samples.empty()) {
      Eigen::Vector3d avg_acc = Eigen::Vector3d::Zero();
      for (const auto& s : samples) {
        avg_acc += s.accel;
      }
      avg_acc /= static_cast<double>(samples.size());
      if (std::abs(avg_acc.norm() - cfg_.imu_noise.gravity_magnitude) < 2.5) {
        const Eigen::Matrix3d R0 = math::gravityAlignedRotation(avg_acc);
        const Eigen::Quaterniond q0(R0);
        // Re-propagate window poses from kf[0] with corrected R0
        NavState st = slotToNavState(*keyframes_[0]);
        st.q = q0;
        navStateToSlot(st, *keyframes_[0]);
        for (std::size_t k = 1; k < keyframes_.size(); ++k) {
          propagateStateWithImu(st, keyframes_[k]->preint_from_prev.rawSamples());
          navStateToSlot(st, *keyframes_[k]);
        }
      }
    }
  }

  const int tri_count = triangulateLandmarks();
  if (tri_count < 8) {
    // Not enough parallax yet; if window grew large, keep sliding safely
    if (static_cast<int>(keyframes_.size()) > cfg_.window_size) {
      // Drop oldest cleanly without marginalization prior before init
      keyframes_.pop_front();
      for (auto it = landmarks_.begin(); it != landmarks_.end();) {
        for (auto& obs : it->second.observations) {
          obs.kf_idx -= 1;
        }
        it->second.observations.erase(
            std::remove_if(it->second.observations.begin(), it->second.observations.end(),
                           [](const auto& o) { return o.kf_idx < 0; }),
            it->second.observations.end());
        if (it->second.observations.empty()) {
          it = landmarks_.erase(it);
        } else {
          it->second.host_kf_idx = it->second.observations.front().kf_idx;
          ++it;
        }
      }
    }
    return;
  }

  initialized_ = true;
  solveSlidingWindow();
  cullOutlierLandmarks();
  syncStateFromLatestKeyframe();
}

int SlidingWindowVio::triangulateLandmarks() {
  int total_initialized = 0;
  for (auto& [id, lm] : landmarks_) {
    if (lm.outlier) {
      continue;
    }
    if (lm.initialized) {
      ++total_initialized;
      continue;
    }
    if (lm.observations.size() < 2) {
      continue;
    }

    const int host_idx = lm.host_kf_idx;
    if (host_idx < 0 || host_idx >= static_cast<int>(keyframes_.size())) {
      continue;
    }

    // Host camera pose T_WC_host
    const auto& host_slot = *keyframes_[host_idx];
    const Eigen::Vector3d p_wh(host_slot.pose[0], host_slot.pose[1], host_slot.pose[2]);
    const Eigen::Quaterniond q_wh =
        Eigen::Map<const Eigen::Quaterniond>(host_slot.pose.data() + 3).normalized();
    const Eigen::Matrix3d R_wh = q_wh.toRotationMatrix();
    const Eigen::Matrix3d R_wc_h = R_wh * cfg_.R_bc;
    const Eigen::Vector3d t_wc_h = R_wh * cfg_.t_bc + p_wh;

    // Check parallax against last observation
    const auto& last_obs = lm.observations.back();
    if (last_obs.kf_idx <= host_idx ||
        last_obs.kf_idx >= static_cast<int>(keyframes_.size())) {
      continue;
    }
    const auto& first_obs = lm.observations.front();
    const double norm_parallax = (last_obs.norm_plane - first_obs.norm_plane).norm();

    const auto& last_slot = *keyframes_[last_obs.kf_idx];
    const Eigen::Vector3d p_wl(last_slot.pose[0], last_slot.pose[1], last_slot.pose[2]);
    const double baseline = (p_wl - p_wh).norm();
    if (norm_parallax < cfg_.min_triangulation_parallax_norm && baseline < 0.05) {
      continue;
    }

    // Multi-view DLT in host camera frame
    const int num_obs = static_cast<int>(lm.observations.size());
    Eigen::MatrixXd A(2 * num_obs, 4);
    int row = 0;
    for (const auto& obs : lm.observations) {
      if (obs.kf_idx < 0 || obs.kf_idx >= static_cast<int>(keyframes_.size())) {
        continue;
      }
      const auto& kf = *keyframes_[obs.kf_idx];
      const Eigen::Vector3d p_wk(kf.pose[0], kf.pose[1], kf.pose[2]);
      const Eigen::Quaterniond q_wk =
          Eigen::Map<const Eigen::Quaterniond>(kf.pose.data() + 3).normalized();
      const Eigen::Matrix3d R_wc_k = q_wk.toRotationMatrix() * cfg_.R_bc;
      const Eigen::Vector3d t_wc_k = q_wk.toRotationMatrix() * cfg_.t_bc + p_wk;

      // T_Ck_Ch = T_Ck_W * T_W_Ch
      const Eigen::Matrix3d R_ck_ch = R_wc_k.transpose() * R_wc_h;
      const Eigen::Vector3d t_ck_ch = R_wc_k.transpose() * (t_wc_h - t_wc_k);

      Eigen::Matrix<double, 3, 4> P;
      P.leftCols<3>() = R_ck_ch;
      P.col(3) = t_ck_ch;

      A.row(row++) = obs.norm_plane.x() * P.row(2) - P.row(0);
      A.row(row++) = obs.norm_plane.y() * P.row(2) - P.row(1);
    }

    if (row < 4) {
      continue;
    }

    Eigen::JacobiSVD<Eigen::MatrixXd> svd(A.topRows(row), Eigen::ComputeFullV);
    const Eigen::Vector4d X = svd.matrixV().col(3);
    if (std::abs(X(3)) < 1e-8) {
      continue;
    }
    const Eigen::Vector3d p_ch = X.head<3>() / X(3);
    if (p_ch.z() < 0.15 || p_ch.z() > 80.0) {
      continue;
    }

    lm.inv_depth = 1.0 / p_ch.z();
    lm.initialized = true;
    ++total_initialized;
  }
  return total_initialized;
}

void SlidingWindowVio::solveSlidingWindow() {
  if (keyframes_.size() < 2) {
    return;
  }

  ceres::Problem::Options prob_opts;
  prob_opts.manifold_ownership = ceres::DO_NOT_TAKE_OWNERSHIP;
  prob_opts.loss_function_ownership = ceres::DO_NOT_TAKE_OWNERSHIP;
  ceres::Problem problem(prob_opts);

  PoseManifold pose_manifold;
  ceres::CauchyLoss cauchy_loss(1.0);

  for (auto& kf : keyframes_) {
    problem.AddParameterBlock(kf->pose.data(), 7, &pose_manifold);
    problem.AddParameterBlock(kf->sb.data(), 9);
  }

  // 1. Marginalization prior OR initial gauge prior on keyframes_[0]
  if (last_marg_info_ && last_marg_info_->valid()) {
    std::unordered_set<double*> active_addrs;
    active_addrs.reserve(keyframes_.size() * 2);
    for (const auto& kf : keyframes_) {
      active_addrs.insert(kf->pose.data());
      active_addrs.insert(kf->sb.data());
    }
    bool all_present = true;
    for (double* addr : last_marg_info_->keep_block_addrs_) {
      if (active_addrs.find(addr) == active_addrs.end()) {
        all_present = false;
        break;
      }
    }
    if (all_present) {
      auto* marg_factor = new MarginalizationFactor(last_marg_info_);
      problem.AddResidualBlock(marg_factor, nullptr, last_marg_info_->keep_block_addrs_);
    }
  } else {
    // Fix gauge at keyframe 0 (position + orientation prior matching initial gravity alignment)
    const Eigen::Vector3d p0(keyframes_[0]->pose[0], keyframes_[0]->pose[1], keyframes_[0]->pose[2]);
    const Eigen::Quaterniond q0 =
        Eigen::Map<const Eigen::Quaterniond>(keyframes_[0]->pose.data() + 3).normalized();
    Eigen::Matrix<double, 6, 1> prior_sqrt_info;
    prior_sqrt_info << 1e3, 1e3, 1e3, 1e3, 1e3, 1e3;
    auto* prior_factor = new PosePriorFactor(p0, q0, prior_sqrt_info);
    problem.AddResidualBlock(prior_factor, nullptr, keyframes_[0]->pose.data());
  }

  // 2. IMU preintegration factors between consecutive keyframes
  for (std::size_t k = 1; k < keyframes_.size(); ++k) {
    auto& prev_kf = *keyframes_[k - 1];
    auto& curr_kf = *keyframes_[k];
    if (curr_kf.preint_from_prev.deltaT() <= 1e-5) {
      continue;
    }
    // Repropagate if bias moved noticeably from linearization point
    const Eigen::Vector3d ba_curr(prev_kf.sb[3], prev_kf.sb[4], prev_kf.sb[5]);
    const Eigen::Vector3d bg_curr(prev_kf.sb[6], prev_kf.sb[7], prev_kf.sb[8]);
    if ((ba_curr - curr_kf.preint_from_prev.linearizedBa()).norm() > 0.05 ||
        (bg_curr - curr_kf.preint_from_prev.linearizedBg()).norm() > 0.02) {
      curr_kf.preint_from_prev.repropagate(ba_curr, bg_curr);
    }

    auto* imu_factor = new ImuPreintegrationFactor(curr_kf.preint_from_prev, gravity_world_);
    problem.AddResidualBlock(imu_factor, nullptr,
                             prev_kf.pose.data(), prev_kf.sb.data(),
                             curr_kf.pose.data(), curr_kf.sb.data());
  }

  // 3. Visual reprojection factors (inverse-depth parameterized)
  for (auto& [id, lm] : landmarks_) {
    if (!lm.initialized || lm.outlier || lm.observations.size() < 2) {
      continue;
    }
    const int host_idx = lm.host_kf_idx;
    if (host_idx < 0 || host_idx >= static_cast<int>(keyframes_.size())) {
      continue;
    }
    const auto& host_obs = lm.observations.front();
    bool added = false;
    for (std::size_t m = 1; m < lm.observations.size(); ++m) {
      const int target_idx = lm.observations[m].kf_idx;
      if (target_idx <= host_idx || target_idx >= static_cast<int>(keyframes_.size())) {
        continue;
      }
      auto* vis_factor = new VisualReprojectionFactor(
          host_obs.norm_plane, lm.observations[m].norm_plane,
          cfg_.R_bc, cfg_.t_bc, visual_sqrt_info_);
      problem.AddResidualBlock(vis_factor, &cauchy_loss,
                               keyframes_[host_idx]->pose.data(),
                               keyframes_[target_idx]->pose.data(),
                               &lm.inv_depth);
      added = true;
    }
    if (added) {
      problem.SetParameterLowerBound(&lm.inv_depth, 0, 1e-3);
      problem.SetParameterUpperBound(&lm.inv_depth, 0, 10.0);
    }
  }

  ceres::Solver::Options options;
  options.linear_solver_type = ceres::DENSE_SCHUR;
  options.trust_region_strategy_type = ceres::LEVENBERG_MARQUARDT;
  options.max_num_iterations = cfg_.max_solver_iterations;
  options.max_solver_time_in_seconds = cfg_.max_solver_time_sec;
  options.num_threads = 1;
  options.minimizer_progress_to_stdout = false;

  ceres::Solver::Summary summary;
  ceres::Solve(options, &problem, &summary);
}

void SlidingWindowVio::cullOutlierLandmarks() {
  const double focal = 0.5 * (cfg_.camera.fx + cfg_.camera.fy);
  const double norm_thresh = cfg_.reproj_outlier_thresh_px / focal;

  for (auto& [id, lm] : landmarks_) {
    if (!lm.initialized || lm.outlier) {
      continue;
    }
    if (lm.inv_depth <= 1e-3 || lm.inv_depth >= 10.0) {
      lm.outlier = true;
      continue;
    }
    const int host_idx = lm.host_kf_idx;
    if (host_idx < 0 || host_idx >= static_cast<int>(keyframes_.size())) {
      continue;
    }
    const auto& host_kf = *keyframes_[host_idx];
    const Eigen::Vector3d p_wh(host_kf.pose[0], host_kf.pose[1], host_kf.pose[2]);
    const Eigen::Matrix3d R_wh =
        Eigen::Map<const Eigen::Quaterniond>(host_kf.pose.data() + 3).normalized().toRotationMatrix();

    const double depth = 1.0 / lm.inv_depth;
    const Eigen::Vector2d& uv_h = lm.observations.front().norm_plane;
    const Eigen::Vector3d p_ch(uv_h.x() * depth, uv_h.y() * depth, depth);
    const Eigen::Vector3d p_w = R_wh * (cfg_.R_bc * p_ch + cfg_.t_bc) + p_wh;

    double max_err = 0.0;
    for (std::size_t m = 1; m < lm.observations.size(); ++m) {
      const int t_idx = lm.observations[m].kf_idx;
      if (t_idx < 0 || t_idx >= static_cast<int>(keyframes_.size())) {
        continue;
      }
      const auto& tkf = *keyframes_[t_idx];
      const Eigen::Vector3d p_wt(tkf.pose[0], tkf.pose[1], tkf.pose[2]);
      const Eigen::Matrix3d R_wt =
          Eigen::Map<const Eigen::Quaterniond>(tkf.pose.data() + 3).normalized().toRotationMatrix();
      const Eigen::Vector3d p_ct = cfg_.R_bc.transpose() * (R_wt.transpose() * (p_w - p_wt) - cfg_.t_bc);
      if (p_ct.z() <= 0.05) {
        lm.outlier = true;
        break;
      }
      const Eigen::Vector2d proj(p_ct.x() / p_ct.z(), p_ct.y() / p_ct.z());
      max_err = std::max(max_err, (proj - lm.observations[m].norm_plane).norm());
    }
    if (max_err > norm_thresh) {
      lm.outlier = true;
    }
  }
}

void SlidingWindowVio::marginalizeOldest() {
  if (keyframes_.size() <= 2) {
    return;
  }

  auto marg_info = std::make_shared<MarginalizationInfo>();

  // 1. Carry forward previous marginalization prior, dropping blocks belonging to keyframes_[0]
  if (last_marg_info_ && last_marg_info_->valid()) {
    std::vector<int> drop_indices;
    for (std::size_t i = 0; i < last_marg_info_->keep_block_addrs_.size(); ++i) {
      double* addr = last_marg_info_->keep_block_addrs_[i];
      if (addr == keyframes_[0]->pose.data() || addr == keyframes_[0]->sb.data()) {
        drop_indices.push_back(static_cast<int>(i));
      }
    }
    if (!drop_indices.empty()) {
      auto block = std::make_unique<ResidualBlockInfo>();
      block->cost_function = std::make_unique<MarginalizationFactor>(last_marg_info_);
      block->parameter_blocks = last_marg_info_->keep_block_addrs_;
      block->drop_indices = std::move(drop_indices);
      marg_info->addResidualBlock(std::move(block));
    }
  }

  // 2. IMU preintegration factor between keyframes_[0] and keyframes_[1]
  if (keyframes_[1]->preint_from_prev.deltaT() > 1e-5) {
    auto block = std::make_unique<ResidualBlockInfo>();
    block->cost_function = std::make_unique<ImuPreintegrationFactor>(
        keyframes_[1]->preint_from_prev, gravity_world_);
    block->parameter_blocks = {
        keyframes_[0]->pose.data(), keyframes_[0]->sb.data(),
        keyframes_[1]->pose.data(), keyframes_[1]->sb.data()};
    block->drop_indices = {0, 1};
    marg_info->addResidualBlock(std::move(block));
  }

  // 3. Visual factors for landmarks hosted in keyframes_[0] (drop both pose[0] and inv_depth)
  for (auto& [id, lm] : landmarks_) {
    if (!lm.initialized || lm.outlier || lm.host_kf_idx != 0 || lm.observations.size() < 2) {
      continue;
    }
    const auto& host_obs = lm.observations.front();
    for (std::size_t m = 1; m < lm.observations.size(); ++m) {
      const int target_idx = lm.observations[m].kf_idx;
      if (target_idx <= 0 || target_idx >= static_cast<int>(keyframes_.size())) {
        continue;
      }
      auto block = std::make_unique<ResidualBlockInfo>();
      block->cost_function = std::make_unique<VisualReprojectionFactor>(
          host_obs.norm_plane, lm.observations[m].norm_plane,
          cfg_.R_bc, cfg_.t_bc, visual_sqrt_info_);
      block->loss_function = std::make_unique<ceres::CauchyLoss>(1.0);
      block->parameter_blocks = {
          keyframes_[0]->pose.data(),
          keyframes_[target_idx]->pose.data(),
          &lm.inv_depth};
      block->drop_indices = {0, 2};
      marg_info->addResidualBlock(std::move(block));
    }
  }

  marg_info->marginalize();
  if (marg_info->valid()) {
    last_marg_info_ = std::move(marg_info);
  }

  // Compute 3D world positions of surviving landmarks hosted in 0 before popping 0
  std::unordered_map<std::uint64_t, Eigen::Vector3d> reanchor_world_pts;
  {
    const auto& kf0 = *keyframes_[0];
    const Eigen::Vector3d p_w0(kf0.pose[0], kf0.pose[1], kf0.pose[2]);
    const Eigen::Matrix3d R_w0 =
        Eigen::Map<const Eigen::Quaterniond>(kf0.pose.data() + 3).normalized().toRotationMatrix();
    for (const auto& [id, lm] : landmarks_) {
      if (lm.initialized && !lm.outlier && lm.host_kf_idx == 0 && lm.observations.size() >= 3) {
        const double depth = 1.0 / lm.inv_depth;
        const Eigen::Vector2d& uv = lm.observations.front().norm_plane;
        const Eigen::Vector3d p_c0(uv.x() * depth, uv.y() * depth, depth);
        reanchor_world_pts.emplace(id, R_w0 * (cfg_.R_bc * p_c0 + cfg_.t_bc) + p_w0);
      }
    }
  }

  // Slide window: pop keyframes_[0] and shift landmark indices
  keyframes_.pop_front();
  for (auto it = landmarks_.begin(); it != landmarks_.end();) {
    auto& lm = it->second;
    const bool was_host_zero = (lm.host_kf_idx == 0);
    for (auto& obs : lm.observations) {
      obs.kf_idx -= 1;
    }
    lm.observations.erase(
        std::remove_if(lm.observations.begin(), lm.observations.end(),
                       [](const auto& o) { return o.kf_idx < 0; }),
        lm.observations.end());

    if (lm.observations.empty() || lm.outlier) {
      it = landmarks_.erase(it);
    } else if (was_host_zero) {
      auto wp_it = reanchor_world_pts.find(lm.id);
      if (wp_it != reanchor_world_pts.end() && lm.observations.size() >= 2) {
        const int new_host = lm.observations.front().kf_idx;
        const auto& new_kf = *keyframes_[new_host];
        const Eigen::Vector3d p_wn(new_kf.pose[0], new_kf.pose[1], new_kf.pose[2]);
        const Eigen::Matrix3d R_wn =
            Eigen::Map<const Eigen::Quaterniond>(new_kf.pose.data() + 3).normalized().toRotationMatrix();
        const Eigen::Vector3d p_cn =
            cfg_.R_bc.transpose() * (R_wn.transpose() * (wp_it->second - p_wn) - cfg_.t_bc);
        if (p_cn.z() > 0.15 && p_cn.z() < 80.0) {
          lm.host_kf_idx = new_host;
          lm.inv_depth = 1.0 / p_cn.z();
          lm.initialized = true;
          ++it;
          continue;
        }
      }
      it = landmarks_.erase(it);
    } else {
      lm.host_kf_idx = lm.observations.front().kf_idx;
      ++it;
    }
  }
}

void SlidingWindowVio::syncStateFromLatestKeyframe() {
  if (keyframes_.empty()) {
    return;
  }
  current_state_ = slotToNavState(*keyframes_.back());
}

}  // namespace vio::backend
