#include "locomotion/c_api.h"

#include <algorithm>
#include <cstring>

#include "locomotion/controller.hpp"

struct LocoHandle {
  locomotion::LocomotionController ctrl;
};

extern "C" {

LocoHandle* loco_create(int policy_decimation) {
  locomotion::ControllerConfig cfg;
  cfg.policy_decimation = std::max(1, policy_decimation);
  auto* h = new LocoHandle{locomotion::LocomotionController(cfg)};
  return h;
}

void loco_destroy(LocoHandle* handle) {
  delete handle;
}

int loco_load_weights(LocoHandle* handle, const char* path) {
  if (!handle || !path) return 0;
  return handle->ctrl.load_weights(std::string(path)) ? 1 : 0;
}

void loco_reset(LocoHandle* handle, float initial_temp_c) {
  if (!handle) return;
  handle->ctrl.reset(initial_temp_c);
}

void loco_step(LocoHandle* handle, const LocoState* state, LocoCommand* out_cmd) {
  if (!handle || !state || !out_cmd) return;

  locomotion::RobotState s{};
  std::memcpy(s.base_ang_vel.data(), state->base_ang_vel, sizeof(s.base_ang_vel));
  std::memcpy(s.projected_gravity.data(), state->projected_gravity, sizeof(s.projected_gravity));
  std::memcpy(s.base_lin_acc.data(), state->base_lin_acc, sizeof(s.base_lin_acc));
  std::memcpy(s.q.data(), state->q, sizeof(s.q));
  std::memcpy(s.dq.data(), state->dq, sizeof(s.dq));
  std::memcpy(s.tau_meas.data(), state->tau_meas, sizeof(s.tau_meas));
  std::memcpy(s.vel_cmd.data(), state->vel_cmd, sizeof(s.vel_cmd));

  locomotion::PolicyCommand res = handle->ctrl.step(s);

  std::memcpy(out_cmd->action, res.action.data(), sizeof(out_cmd->action));
  std::memcpy(out_cmd->q_target, res.q_target.data(), sizeof(out_cmd->q_target));
  std::memcpy(out_cmd->tau_raw, res.tau_raw.data(), sizeof(out_cmd->tau_raw));
  std::memcpy(out_cmd->tau_cmd, res.tau_cmd.data(), sizeof(out_cmd->tau_cmd));
  std::memcpy(out_cmd->rma_latent, res.rma.latent.data(), sizeof(out_cmd->rma_latent));
  out_cmd->friction_est = res.rma.friction_est;
  out_cmd->slope_x_est = res.rma.slope_x_est;
  out_cmd->slope_y_est = res.rma.slope_y_est;
  out_cmd->payload_kg_est = res.rma.payload_kg_est;
  std::memcpy(out_cmd->height_map, res.terrain.height_map.data(), sizeof(out_cmd->height_map));
  std::memcpy(out_cmd->foot_pos_body, res.terrain.foot_pos_body.data(), sizeof(out_cmd->foot_pos_body));
  std::memcpy(out_cmd->foot_force_est, res.terrain.foot_force_est.data(), sizeof(out_cmd->foot_force_est));
  std::memcpy(out_cmd->contact_prob, res.terrain.contact_prob.data(), sizeof(out_cmd->contact_prob));
  std::memcpy(out_cmd->slip_ratio, res.terrain.slip_ratio.data(), sizeof(out_cmd->slip_ratio));
  std::memcpy(out_cmd->winding_temp_c, res.thermal.winding_temp_c.data(), sizeof(out_cmd->winding_temp_c));
  out_cmd->max_winding_temp_c = res.thermal.max_winding_temp_c;
  for (int i = 0; i < 12; ++i) {
    out_cmd->rate_clamped[i] = res.thermal.rate_clamped[i] ? 1 : 0;
    out_cmd->thermal_clamped[i] = res.thermal.thermal_clamped[i] ? 1 : 0;
  }
  out_cmd->emergency_fault = res.thermal.emergency_fault ? 1 : 0;
  out_cmd->inference_time_us = res.inference_time_us;
}

}  // extern "C"
