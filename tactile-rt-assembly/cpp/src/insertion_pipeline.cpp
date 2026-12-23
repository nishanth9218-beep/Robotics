#include "tactile_rt/insertion_pipeline.hpp"

#include <algorithm>
#include <cmath>

namespace tactile_rt {

namespace {
constexpr double kTwoPi = 6.28318530717958647692;
}  // namespace

InsertionPipeline::InsertionPipeline(const PipelineConfig& config)
    : config_(config), controller_(config.gains, config.limits) {
  controller_.Reset(config_.dt_s);
}

void InsertionPipeline::Configure(const PipelineConfig& config) noexcept {
  config_ = config;
  controller_.SetGains(config_.gains);
  controller_.SetLimits(config_.limits);
  controller_.Reset(config_.dt_s);
}

void InsertionPipeline::Reset(const Pose6D& start_pose) noexcept {
  start_pose_ = start_pose;
  start_pose_.orientation.normalize();
  filtered_wrench_ = Wrench6D{};
  filtered_tactile_ = TactileFrame{};
  prev_10ms_wrench_ = Wrench6D{};
  for (auto& slot : ft_deriv_hist_) {
    slot.fill(0.0);
  }
  prev_fz_1ms_ = 0.0;
  latch_phase_ = LatchPhase::kApproach;
  peak_axial_force_n_ = 0.0;
  latch_hold_z_m_ = start_pose.position.z();
  pressing_start_cycle_ = 0;
  latch_detect_cycle_ = 0;

  last_obs_.fill(0.0);
  last_residual_ = ResidualAction{};
  step_count_ = 0;
  start_time_s_ = 0.0;
  initialized_ = true;
  controller_.Reset(config_.dt_s);
}

bool InsertionPipeline::LoadResidualPolicy(const std::string& weights_path) {
  return policy_.LoadFromFile(weights_path);
}

void InsertionPipeline::UpdateFiltersAndHistory(const SensorInput& raw_input) noexcept {
  const double a = config_.sensor_ema_alpha;
  const double b = 1.0 - a;
  if (step_count_ == 0) {
    filtered_wrench_ = raw_input.ft_wrench;
    filtered_tactile_ = raw_input.tactile;
    prev_10ms_wrench_ = filtered_wrench_;
    prev_fz_1ms_ = -raw_input.ft_wrench.force.z();
  } else {
    filtered_wrench_.force = a * raw_input.ft_wrench.force + b * filtered_wrench_.force;
    filtered_wrench_.torque = a * raw_input.ft_wrench.torque + b * filtered_wrench_.torque;
    for (size_t i = 0; i < kNumTactileTaxels; ++i) {
      filtered_tactile_.taxels[i] = a * raw_input.tactile.taxels[i] + b * filtered_tactile_.taxels[i];
    }
  }

  // Update 100 Hz F/T derivative temporal window (5 steps = 50 ms)
  const int deriv_decim = std::max(1, config_.ft_deriv_decimation);
  if (step_count_ > 0 && (step_count_ % static_cast<uint64_t>(deriv_decim) == 0)) {
    const double inv_win_s = 1.0 / (static_cast<double>(deriv_decim) * config_.dt_s);
    const Eigen::Vector3d df = (filtered_wrench_.force - prev_10ms_wrench_.force) * inv_win_s;
    const Eigen::Vector3d dt = (filtered_wrench_.torque - prev_10ms_wrench_.torque) * inv_win_s;
    prev_10ms_wrench_ = filtered_wrench_;

    // Shift oldest out, place newest at index 0
    for (size_t k = kFtDerivHistorySteps - 1; k > 0; --k) {
      ft_deriv_hist_[k] = ft_deriv_hist_[k - 1];
    }
    ft_deriv_hist_[0] = {df.x(), df.y(), df.z(), dt.x(), dt.y(), dt.z()};
  }
}

void InsertionPipeline::UpdateLatchDetector(const SensorInput& raw_input) noexcept {
  if (config_.task_mode != AssemblyTaskMode::kDdr5SnapFit) {
    return;
  }
  const double raw_axial_n = -raw_input.ft_wrench.force.z();
  const double filt_axial_n = -filtered_wrench_.force.z();
  const double drop_rate_n_per_s = (prev_fz_1ms_ - raw_axial_n) / std::max(config_.dt_s, 1e-5);
  prev_fz_1ms_ = raw_axial_n;

  if (latch_phase_ == LatchPhase::kApproach) {
    if (filt_axial_n >= config_.latch_engage_force_n) {
      latch_phase_ = LatchPhase::kPressing;
      pressing_start_cycle_ = step_count_;
      peak_axial_force_n_ = filt_axial_n;
    }
  } else if (latch_phase_ == LatchPhase::kPressing) {
    // Track sustained filtered peak force to reject 1 ms impact spikes.
    peak_axial_force_n_ = std::max(peak_axial_force_n_, filt_axial_n);
    const uint64_t pressing_ms = step_count_ - pressing_start_cycle_;
    const double drop_from_peak = peak_axial_force_n_ - raw_axial_n;
    const bool sharp_drop =
        (drop_from_peak >= config_.latch_drop_delta_n) ||
        (drop_rate_n_per_s >= config_.latch_drop_rate_n_per_s && drop_from_peak >= 6.0);
    if (pressing_ms >= 5 && peak_axial_force_n_ >= config_.latch_peak_min_n && sharp_drop) {
      latch_phase_ = LatchPhase::kLatchedHold;
      latch_hold_z_m_ = raw_input.ee_pose.position.z();
      latch_detect_cycle_ = step_count_;
    }
  }
}

void InsertionPipeline::BuildObservation(const SensorInput& filtered, const Pose6D& nominal_target) noexcept {
  const Eigen::Vector3d rel_pos = filtered.ee_pose.position - start_pose_.position;
  const Eigen::Vector3d rel_rot =
      CartesianImpedanceController::ComputeOrientationError(filtered.ee_pose.orientation, start_pose_.orientation);

  // 0..2: relative position (m), 3..5: relative rotation log-map (rad)
  last_obs_[0] = rel_pos.x();
  last_obs_[1] = rel_pos.y();
  last_obs_[2] = rel_pos.z();
  last_obs_[3] = rel_rot.x();
  last_obs_[4] = rel_rot.y();
  last_obs_[5] = rel_rot.z();

  // 6..11: twist
  last_obs_[6] = filtered.ee_twist.linear.x();
  last_obs_[7] = filtered.ee_twist.linear.y();
  last_obs_[8] = filtered.ee_twist.linear.z();
  last_obs_[9] = filtered.ee_twist.angular.x();
  last_obs_[10] = filtered.ee_twist.angular.y();
  last_obs_[11] = filtered.ee_twist.angular.z();

  // 12..17: filtered 6-axis F/T wrench
  last_obs_[12] = filtered.ft_wrench.force.x();
  last_obs_[13] = filtered.ft_wrench.force.y();
  last_obs_[14] = filtered.ft_wrench.force.z();
  last_obs_[15] = filtered.ft_wrench.torque.x();
  last_obs_[16] = filtered.ft_wrench.torque.y();
  last_obs_[17] = filtered.ft_wrench.torque.z();

  // 18..33: 16-taxel tactile array
  for (size_t i = 0; i < kNumTactileTaxels; ++i) {
    last_obs_[18 + i] = filtered.tactile.taxels[i];
  }

  // 34..35: controller's own nominal XY spiral reference offset (m)
  last_obs_[34] = nominal_target.position.x() - start_pose_.position.x();
  last_obs_[35] = nominal_target.position.y() - start_pose_.position.y();

  // 36..65: 5-step x 100 Hz F/T derivative history (dF/dt, dTau/dt)
  for (size_t k = 0; k < kFtDerivHistorySteps; ++k) {
    const size_t base = kBaseObsDim + k * kFtDerivDim;
    for (size_t j = 0; j < kFtDerivDim; ++j) {
      last_obs_[base + j] = ft_deriv_hist_[k][j];
    }
  }
}

Pose6D InsertionPipeline::ComputeNominalTarget(double elapsed_s, const SensorInput& filtered) const noexcept {
  Pose6D target = start_pose_;

  if (config_.task_mode == AssemblyTaskMode::kDdr5SnapFit &&
      latch_phase_ == LatchPhase::kLatchedHold) {
    // Freeze Z reference at latched position immediately to protect PCB
    target.position.z() = latch_hold_z_m_;
    return target;
  }

  const double vel = (config_.task_mode == AssemblyTaskMode::kDdr5SnapFit)
      ? 0.035
      : config_.nominal_descent_vel_mps;
  const double dz = -vel * elapsed_s;
  const double max_travel = (config_.task_mode == AssemblyTaskMode::kDdr5SnapFit) ? -0.025 : -0.012;
  const double free_z = start_pose_.position.z() + std::max(dz, max_travel);
  const double z_lead = (config_.task_mode == AssemblyTaskMode::kDdr5SnapFit) ? 0.025 : 0.0020;
  target.position.z() = std::max(free_z, filtered.ee_pose.position.z() - z_lead);

  if (config_.enable_spiral_search && config_.task_mode == AssemblyTaskMode::kUsbcBlind) {
    // Attenuate spiral once plug enters >= 0.4 mm into the receptacle (depth_m = 0.6 mm air + 0.4 mm cavity)
    const double depth_m = start_pose_.position.z() - filtered.ee_pose.position.z();
    const double envelope = std::clamp(1.0 - (depth_m - 0.0010) / 0.0008, 0.0, 1.0);
    const double phase = kTwoPi * config_.spiral_freq_hz * elapsed_s;
    const double r = config_.spiral_radius_max_m * std::min(1.0, elapsed_s / 0.30) * envelope;
    target.position.x() += r * std::cos(phase);
    target.position.y() += r * std::sin(phase);
  }
  return target;
}

ControllerOutput InsertionPipeline::FinishControlStep(const SensorInput& raw_input) noexcept {
  const double elapsed_s = std::max(0.0, raw_input.sim_time_s - start_time_s_);
  const Pose6D nominal_target = ComputeNominalTarget(elapsed_s, raw_input);
  Wrench6D ff{};
  if (config_.task_mode == AssemblyTaskMode::kDdr5SnapFit) {
    ff.force.z() = (latch_phase_ == LatchPhase::kLatchedHold) ? 0.0 : config_.nominal_preload_n;
    if (latch_phase_ == LatchPhase::kLatchedHold) {
      last_residual_.delta_pos.z() = std::max(0.0, last_residual_.delta_pos.z());
    }
  } else {
    // Gentle 2.2 N search preload on rim; boost to 8.0 N once inside mouth to overcome high barrel friction
    const double depth_m = start_pose_.position.z() - raw_input.ee_pose.position.z();
    ff.force.z() = (depth_m >= 0.00105) ? -8.0 : config_.nominal_preload_n;
  }

  ++step_count_;
  ControllerOutput out = controller_.Compute(
      raw_input.ee_pose,
      raw_input.ee_twist,
      nominal_target,
      ff,
      last_residual_);

  if (config_.task_mode == AssemblyTaskMode::kDdr5SnapFit &&
      latch_phase_ == LatchPhase::kLatchedHold) {
    // Immediate <= 1 ms downward force cutoff: zero downward preload, gentle damped hold.
    out.command_wrench.force.z() = std::clamp(out.command_wrench.force.z(), 0.0, 12.0);
  }
  out.latch_detected = (latch_phase_ == LatchPhase::kLatchedHold);
  out.latch_phase = latch_phase_;
  return out;
}

ControllerOutput InsertionPipeline::Step(const SensorInput& raw_input) noexcept {
  if (!initialized_) {
    Reset(raw_input.ee_pose);
    start_time_s_ = raw_input.sim_time_s;
  }

  UpdateFiltersAndHistory(raw_input);
  UpdateLatchDetector(raw_input);

  SensorInput filtered = raw_input;
  filtered.ft_wrench = filtered_wrench_;
  filtered.tactile = filtered_tactile_;
  const double elapsed_s = std::max(0.0, raw_input.sim_time_s - start_time_s_);
  const Pose6D nominal_target = ComputeNominalTarget(elapsed_s, filtered);
  BuildObservation(filtered, nominal_target);

  const int decim = std::max(1, config_.policy_decimation);
  if (config_.enable_residual_policy && policy_.is_loaded() &&
      (step_count_ % static_cast<uint64_t>(decim) == 0)) {
    const ActionArray raw_act = policy_.Infer(last_obs_);
    last_residual_.delta_pos = Eigen::Vector3d(
        raw_act[0] * config_.max_residual_pos_m,
        raw_act[1] * config_.max_residual_pos_m,
        raw_act[2] * config_.max_residual_pos_m);
    last_residual_.delta_rot = Eigen::Vector3d(
        raw_act[3] * config_.max_residual_rot_rad,
        raw_act[4] * config_.max_residual_rot_rad,
        raw_act[5] * config_.max_residual_rot_rad);
  } else if (!config_.enable_residual_policy || !policy_.is_loaded()) {
    last_residual_ = ResidualAction{};
  }

  return FinishControlStep(raw_input);
}

ControllerOutput InsertionPipeline::StepWithExternalResidual(
    const SensorInput& raw_input,
    const ActionArray& normalized_residual) noexcept {
  if (!initialized_) {
    Reset(raw_input.ee_pose);
    start_time_s_ = raw_input.sim_time_s;
  }

  UpdateFiltersAndHistory(raw_input);
  UpdateLatchDetector(raw_input);

  SensorInput filtered = raw_input;
  filtered.ft_wrench = filtered_wrench_;
  filtered.tactile = filtered_tactile_;
  const double elapsed_s = std::max(0.0, raw_input.sim_time_s - start_time_s_);
  const Pose6D nominal_target = ComputeNominalTarget(elapsed_s, filtered);
  BuildObservation(filtered, nominal_target);

  last_residual_.delta_pos = Eigen::Vector3d(
      std::clamp(normalized_residual[0], -1.0, 1.0) * config_.max_residual_pos_m,
      std::clamp(normalized_residual[1], -1.0, 1.0) * config_.max_residual_pos_m,
      std::clamp(normalized_residual[2], -1.0, 1.0) * config_.max_residual_pos_m);
  last_residual_.delta_rot = Eigen::Vector3d(
      std::clamp(normalized_residual[3], -1.0, 1.0) * config_.max_residual_rot_rad,
      std::clamp(normalized_residual[4], -1.0, 1.0) * config_.max_residual_rot_rad,
      std::clamp(normalized_residual[5], -1.0, 1.0) * config_.max_residual_rot_rad);

  return FinishControlStep(raw_input);
}

}  // namespace tactile_rt
