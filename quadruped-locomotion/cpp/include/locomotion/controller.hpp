#pragma once

#include <string>

#include <Eigen/Dense>

#include "locomotion/hil_thermal_guard.hpp"
#include "locomotion/nn_layers.hpp"
#include "locomotion/rma_encoder.hpp"
#include "locomotion/terrain_estimator.hpp"
#include "locomotion/types.hpp"

namespace locomotion {

struct ControllerConfig {
  std::array<float, NUM_JOINTS> default_q = DEFAULT_JOINT_POS;
  std::array<float, NUM_JOINTS> kp = DEFAULT_KP;
  std::array<float, NUM_JOINTS> kd = DEFAULT_KD;
  float action_scale = ACTION_SCALE;
  float control_dt = CONTROL_DT;  // 0.002 s (500 Hz)
  int policy_decimation = 1;      // 1 => full neural inference @ 500 Hz; 5 => 100 Hz actor, 500 Hz RMA/Terrain/HIL
  ThermalConfig thermal{};
};

class LocomotionController {
 public:
  explicit LocomotionController(const ControllerConfig& cfg = ControllerConfig{});

  bool load_weights(const std::string& weights_path);
  void init_zero_weights();
  void reset(float initial_temp_c = 25.0f);

  void set_config(const ControllerConfig& cfg);
  const ControllerConfig& config() const { return cfg_; }

  // Deterministic, zero-allocation 500 Hz control tick.
  PolicyCommand step(const RobotState& state);

  bool weights_loaded() const { return weights_loaded_; }
  uint64_t tick_count() const { return tick_count_; }

 private:
  void push_history(const RobotState& state);
  void build_actor_input(const RobotState& state,
                         const RMAEstimate& rma,
                         const TerrainEstimate& terrain);

  ControllerConfig cfg_{};
  bool weights_loaded_ = false;
  uint64_t tick_count_ = 0;

  // 50 ms (25-tick) sliding window of HIST_FEAT_DIM (57) features: (57, 25) RowMajor
  RowMajorMatrixXf hist_window_;

  // Modules
  RMAEncoder rma_encoder_;
  BlindTerrainEstimator terrain_estimator_;
  HilThermalGuard thermal_guard_;

  // Actor MLP: 69 -> 256 -> 128 -> 64 -> 12
  LinearLayer actor_fc1_;
  LinearLayer actor_fc2_;
  LinearLayer actor_fc3_;
  LinearLayer actor_out_;

  // Pre-allocated scratch buffers
  Eigen::VectorXf actor_in_;
  Eigen::VectorXf actor_h1_;
  Eigen::VectorXf actor_h2_;
  Eigen::VectorXf actor_h3_;
  Eigen::VectorXf actor_action_;

  std::array<float, NUM_JOINTS> prev_action_{};
  RMAEstimate last_rma_{};
  TerrainEstimate last_terrain_{};
};

}  // namespace locomotion
