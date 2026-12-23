#pragma once

#include <array>
#include <string>

#include "tactile_rt/impedance_controller.hpp"
#include "tactile_rt/residual_policy.hpp"
#include "tactile_rt/types.hpp"

namespace tactile_rt {

struct PipelineConfig {
  AssemblyTaskMode task_mode{AssemblyTaskMode::kUsbcBlind};
  ImpedanceGains gains{};
  SafetyLimits limits{};
  double dt_s{0.001};
  int policy_decimation{20};               // 50 Hz policy updates over 1 kHz impedance loop
  int ft_deriv_decimation{10};             // 100 Hz F/T derivative history window (5 steps = 50 ms)
  double sensor_ema_alpha{0.35};           // low-pass filter on F/T and tactile readings
  double nominal_descent_vel_mps{0.015};  // nominal Z descent speed
  double spiral_radius_max_m{0.00088};
  double spiral_freq_hz{4.0};
  double max_residual_pos_m{0.00105};
  double max_residual_rot_rad{0.025};
  double nominal_preload_n{-2.2};
  // Snap-fit DDR5 RAM force-signature state detector parameters
  double latch_engage_force_n{10.0};
  double latch_peak_min_n{28.0};
  double latch_drop_delta_n{10.0};
  double latch_drop_rate_n_per_s{1800.0};
  bool enable_residual_policy{true};
  bool enable_spiral_search{true};
};

/// Full real-time assembly control pipeline:
///   1. Low-pass F/T + tactile filtering (allocation-free)
///   2. 100 Hz temporal F/T derivative history (5 steps) + 64D blind observation assembly
///   3. Snap-fit force-signature latch detector (<= 2 ms cutoff on sharp force drop)
///   4. Classical spiral + downward insertion equilibrium trajectory
///   5. Optional residual MLP policy inference (zero-allocation)
///   6. Passivity-bounded SE(3) Cartesian Impedance Controller
class InsertionPipeline {
 public:
  explicit InsertionPipeline(const PipelineConfig& config = PipelineConfig{});

  void Configure(const PipelineConfig& config) noexcept;
  void Reset(const Pose6D& start_pose) noexcept;
  bool LoadResidualPolicy(const std::string& weights_path);

  [[nodiscard]] ControllerOutput Step(const SensorInput& raw_input) noexcept;
  [[nodiscard]] ControllerOutput StepWithExternalResidual(
      const SensorInput& raw_input,
      const ActionArray& normalized_residual) noexcept;

  [[nodiscard]] const ObservationArray& last_observation() const noexcept { return last_obs_; }
  [[nodiscard]] const ResidualAction& last_residual_action() const noexcept { return last_residual_; }
  [[nodiscard]] bool has_residual_policy() const noexcept { return policy_.is_loaded(); }
  [[nodiscard]] LatchPhase latch_phase() const noexcept { return latch_phase_; }
  [[nodiscard]] double peak_axial_force_n() const noexcept { return peak_axial_force_n_; }
  [[nodiscard]] uint64_t latch_detect_cycle() const noexcept { return latch_detect_cycle_; }

 private:
  void UpdateFiltersAndHistory(const SensorInput& raw_input) noexcept;
  void UpdateLatchDetector(const SensorInput& raw_input) noexcept;
  void BuildObservation(const SensorInput& filtered, const Pose6D& nominal_target) noexcept;
  Pose6D ComputeNominalTarget(double elapsed_s, const SensorInput& filtered) const noexcept;
  ControllerOutput FinishControlStep(const SensorInput& raw_input) noexcept;

  PipelineConfig config_;
  CartesianImpedanceController controller_;
  ResidualMlpPolicy policy_;

  Pose6D start_pose_{};
  Wrench6D filtered_wrench_{};
  TactileFrame filtered_tactile_{};

  // Fixed-capacity 100 Hz F/T derivative history (zero heap allocations)
  Wrench6D prev_10ms_wrench_{};
  std::array<std::array<double, kFtDerivDim>, kFtDerivHistorySteps> ft_deriv_hist_{};
  double prev_fz_1ms_{0.0};

  // Snap-fit force-signature state machine
  LatchPhase latch_phase_{LatchPhase::kApproach};
  double peak_axial_force_n_{0.0};
  double latch_hold_z_m_{0.0};
  uint64_t pressing_start_cycle_{0};
  uint64_t latch_detect_cycle_{0};

  ObservationArray last_obs_{};
  ResidualAction last_residual_{};
  uint64_t step_count_{0};
  double start_time_s_{0.0};
  bool initialized_{false};
};

}  // namespace tactile_rt
