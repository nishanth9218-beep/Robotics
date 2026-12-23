#include "locomotion/controller.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>

namespace locomotion {

LocomotionController::LocomotionController(const ControllerConfig& cfg)
    : cfg_(cfg), thermal_guard_(cfg.thermal) {
  init_zero_weights();
  reset(cfg_.thermal.ambient_temp_c);
}

void LocomotionController::init_zero_weights() {
  rma_encoder_.init_zero();
  terrain_estimator_.init_zero();

  actor_fc1_.init_zero(ACTOR_INPUT_DIM, 256);
  actor_fc2_.init_zero(256, 128);
  actor_fc3_.init_zero(128, 64);
  actor_out_.init_zero(64, NUM_JOINTS);

  hist_window_ = RowMajorMatrixXf::Zero(HIST_FEAT_DIM, HISTORY_LEN);
  actor_in_ = Eigen::VectorXf::Zero(ACTOR_INPUT_DIM);
  actor_h1_ = Eigen::VectorXf::Zero(256);
  actor_h2_ = Eigen::VectorXf::Zero(128);
  actor_h3_ = Eigen::VectorXf::Zero(64);
  actor_action_ = Eigen::VectorXf::Zero(NUM_JOINTS);
  weights_loaded_ = false;
}

bool LocomotionController::load_weights(const std::string& weights_path) {
  WeightStore store;
  if (!store.load_from_file(weights_path)) {
    return false;
  }
  init_zero_weights();
  if (!rma_encoder_.load(store)) return false;
  if (!terrain_estimator_.load(store)) return false;
  if (!actor_fc1_.load(store, "actor.fc1", ACTOR_INPUT_DIM, 256)) return false;
  if (!actor_fc2_.load(store, "actor.fc2", 256, 128)) return false;
  if (!actor_fc3_.load(store, "actor.fc3", 128, 64)) return false;
  if (!actor_out_.load(store, "actor.out", 64, NUM_JOINTS)) return false;

  weights_loaded_ = true;
  return true;
}

void LocomotionController::reset(float initial_temp_c) {
  tick_count_ = 0;
  hist_window_.setZero();
  prev_action_.fill(0.0f);
  last_rma_ = RMAEstimate{};
  last_terrain_ = TerrainEstimate{};
  thermal_guard_.reset(initial_temp_c);
}

void LocomotionController::set_config(const ControllerConfig& cfg) {
  cfg_ = cfg;
  thermal_guard_.set_config(cfg.thermal);
}

void LocomotionController::push_history(const RobotState& state) {
  // Shift columns left by 1 (oldest dropped, newest goes to column HISTORY_LEN - 1)
  for (int r = 0; r < HIST_FEAT_DIM; ++r) {
    float* row = hist_window_.row(r).data();
    std::memmove(row, row + 1, static_cast<size_t>(HISTORY_LEN - 1) * sizeof(float));
  }

  const int c = HISTORY_LEN - 1;
  for (int i = 0; i < 3; ++i) {
    hist_window_(0 + i, c) = state.base_ang_vel[i] * 0.25f;
    hist_window_(3 + i, c) = state.projected_gravity[i];
    hist_window_(6 + i, c) = state.base_lin_acc[i] * 0.10f;
  }
  for (int i = 0; i < NUM_JOINTS; ++i) {
    hist_window_(9 + i, c) = state.q[i] - cfg_.default_q[i];
    hist_window_(21 + i, c) = state.dq[i] * 0.05f;
    hist_window_(33 + i, c) = state.tau_meas[i] / 35.0f;
    hist_window_(45 + i, c) = prev_action_[i];
  }
}

void LocomotionController::build_actor_input(const RobotState& state,
                                             const RMAEstimate& rma,
                                             const TerrainEstimate& terrain) {
  int idx = 0;
  for (int i = 0; i < 3; ++i) actor_in_(idx++) = state.base_ang_vel[i] * 0.25f;
  for (int i = 0; i < 3; ++i) actor_in_(idx++) = state.projected_gravity[i];
  for (int i = 0; i < 3; ++i) actor_in_(idx++) = state.vel_cmd[i];
  for (int i = 0; i < NUM_JOINTS; ++i) actor_in_(idx++) = state.q[i] - cfg_.default_q[i];
  for (int i = 0; i < NUM_JOINTS; ++i) actor_in_(idx++) = state.dq[i] * 0.05f;
  for (int i = 0; i < NUM_JOINTS; ++i) actor_in_(idx++) = prev_action_[i];
  for (int i = 0; i < RMA_LATENT_DIM; ++i) actor_in_(idx++) = rma.latent[i];
  for (int i = 0; i < TERRAIN_LATENT_DIM; ++i) actor_in_(idx++) = terrain.terrain_latent[i];
}

PolicyCommand LocomotionController::step(const RobotState& state) {
  const auto t0 = std::chrono::steady_clock::now();

  PolicyCommand cmd{};
  push_history(state);

  // 1. Differentiator #1 & #2 always run over the live 50 ms proprioceptive buffer
  rma_encoder_.infer(hist_window_, last_rma_);
  terrain_estimator_.infer(state, hist_window_, last_terrain_);

  // 2. Policy Actor MLP (every tick at 500 Hz, or decimated if configured)
  const int dec = std::max(1, cfg_.policy_decimation);
  if ((tick_count_ % static_cast<uint64_t>(dec)) == 0) {
    build_actor_input(state, last_rma_, last_terrain_);
    actor_fc1_.forward(actor_in_, actor_h1_, true);
    actor_fc2_.forward(actor_h1_, actor_h2_, true);
    actor_fc3_.forward(actor_h2_, actor_h3_, true);
    actor_out_.forward(actor_h3_, actor_action_, false);
    for (int i = 0; i < NUM_JOINTS; ++i) {
      prev_action_[i] = std::clamp(actor_action_(i), -3.0f, 3.0f);
    }
  }

  cmd.action = prev_action_;
  cmd.rma = last_rma_;
  cmd.terrain = last_terrain_;

  // 3. 500 Hz PD law -> raw joint torque
  for (int i = 0; i < NUM_JOINTS; ++i) {
    const float q_des = cfg_.default_q[i] + cfg_.action_scale * cmd.action[i];
    cmd.q_target[i] = q_des;
    cmd.tau_raw[i] = cfg_.kp[i] * (q_des - state.q[i]) - cfg_.kd[i] * state.dq[i];
  }

  // 4. Differentiator #3: HIL Thermal & Torque-Rate Guard @ 500 Hz
  thermal_guard_.filter_and_step(cmd.tau_raw, state.dq, cfg_.control_dt,
                                 cmd.tau_cmd, cmd.thermal);

  ++tick_count_;
  const auto t1 = std::chrono::steady_clock::now();
  cmd.inference_time_us =
      std::chrono::duration<double, std::micro>(t1 - t0).count();
  return cmd;
}

}  // namespace locomotion
