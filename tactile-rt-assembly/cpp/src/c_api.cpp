#include "tactile_rt/c_api.h"

#include <algorithm>
#include <memory>

#include "tactile_rt/insertion_pipeline.hpp"

struct TactileRtHandle {
  tactile_rt::InsertionPipeline pipeline;
};

namespace {

tactile_rt::PipelineConfig ToCppConfig(const TactileRtConfigC* cfg) {
  tactile_rt::PipelineConfig out{};
  if (!cfg) {
    return out;
  }
  out.task_mode = (cfg->task_mode == 1)
      ? tactile_rt::AssemblyTaskMode::kDdr5SnapFit
      : tactile_rt::AssemblyTaskMode::kUsbcBlind;
  out.gains.stiffness_trans = Eigen::Vector3d(cfg->kp_trans[0], cfg->kp_trans[1], cfg->kp_trans[2]);
  out.gains.stiffness_rot = Eigen::Vector3d(cfg->kp_rot[0], cfg->kp_rot[1], cfg->kp_rot[2]);
  out.gains.virtual_mass = Eigen::Vector3d(cfg->virtual_mass[0], cfg->virtual_mass[1], cfg->virtual_mass[2]);
  out.gains.virtual_inertia = Eigen::Vector3d(cfg->virtual_inertia[0], cfg->virtual_inertia[1], cfg->virtual_inertia[2]);
  out.gains.damping_ratio = cfg->damping_ratio;
  out.limits.max_force_n = cfg->max_force_n;
  out.limits.max_torque_nm = cfg->max_torque_nm;
  out.limits.max_residual_pos_m = cfg->max_residual_pos_m;
  out.limits.max_residual_rot_rad = cfg->max_residual_rot_rad;
  out.max_residual_pos_m = cfg->max_residual_pos_m;
  out.max_residual_rot_rad = cfg->max_residual_rot_rad;
  out.nominal_preload_n = cfg->nominal_preload_n;
  if (cfg->latch_peak_min_n > 0.0) {
    out.latch_peak_min_n = cfg->latch_peak_min_n;
  }
  if (cfg->latch_drop_delta_n > 0.0) {
    out.latch_drop_delta_n = cfg->latch_drop_delta_n;
  }
  out.dt_s = cfg->dt_s > 0.0 ? cfg->dt_s : 0.001;
  out.policy_decimation = std::max(1, cfg->policy_decimation);
  out.enable_residual_policy = cfg->enable_residual_policy != 0;
  out.enable_spiral_search = cfg->enable_spiral_search != 0;
  return out;
}

}  // namespace

extern "C" {

TactileRtHandle* tactile_rt_create(const TactileRtConfigC* config) {
  auto* handle = new TactileRtHandle();
  handle->pipeline.Configure(ToCppConfig(config));
  return handle;
}

void tactile_rt_destroy(TactileRtHandle* handle) {
  delete handle;
}

int tactile_rt_load_weights(TactileRtHandle* handle, const char* path) {
  if (!handle || !path) {
    return 0;
  }
  return handle->pipeline.LoadResidualPolicy(path) ? 1 : 0;
}

void tactile_rt_reset(TactileRtHandle* handle, const double start_pos[3], const double start_quat_wxyz[4]) {
  if (!handle || !start_pos || !start_quat_wxyz) {
    return;
  }
  tactile_rt::Pose6D pose;
  pose.position = Eigen::Vector3d(start_pos[0], start_pos[1], start_pos[2]);
  pose.orientation = Eigen::Quaterniond(
      start_quat_wxyz[0], start_quat_wxyz[1], start_quat_wxyz[2], start_quat_wxyz[3]).normalized();
  handle->pipeline.Reset(pose);
}

static void FillOutput(const tactile_rt::ControllerOutput& ctrl_out,
                       const tactile_rt::ObservationArray& obs,
                       TactileRtOutputC* out) {
  for (int i = 0; i < 3; ++i) {
    out->cmd_force[i] = ctrl_out.command_wrench.force[i];
    out->cmd_torque[i] = ctrl_out.command_wrench.torque[i];
    out->target_pos[i] = ctrl_out.target_pose.position[i];
    out->clamped_residual[i] = ctrl_out.clamped_residual.delta_pos[i];
    out->clamped_residual[3 + i] = ctrl_out.clamped_residual.delta_rot[i];
  }
  out->target_quat_wxyz[0] = ctrl_out.target_pose.orientation.w();
  out->target_quat_wxyz[1] = ctrl_out.target_pose.orientation.x();
  out->target_quat_wxyz[2] = ctrl_out.target_pose.orientation.y();
  out->target_quat_wxyz[3] = ctrl_out.target_pose.orientation.z();

  for (size_t i = 0; i < tactile_rt::kObsDim; ++i) {
    out->obs[i] = obs[i];
  }
  out->energy_tank_j = ctrl_out.energy_tank_j;
  out->safety_clamped = ctrl_out.safety_clamped ? 1 : 0;
  out->latch_detected = ctrl_out.latch_detected ? 1 : 0;
  out->latch_phase = static_cast<int>(ctrl_out.latch_phase);
}

static tactile_rt::SensorInput FromSensorC(const TactileRtSensorC* sensor) {
  tactile_rt::SensorInput in;
  in.ee_pose.position = Eigen::Vector3d(sensor->pos[0], sensor->pos[1], sensor->pos[2]);
  in.ee_pose.orientation = Eigen::Quaterniond(
      sensor->quat_wxyz[0], sensor->quat_wxyz[1], sensor->quat_wxyz[2], sensor->quat_wxyz[3]).normalized();
  in.ee_twist.linear = Eigen::Vector3d(sensor->vel_lin[0], sensor->vel_lin[1], sensor->vel_lin[2]);
  in.ee_twist.angular = Eigen::Vector3d(sensor->vel_ang[0], sensor->vel_ang[1], sensor->vel_ang[2]);
  in.ft_wrench.force = Eigen::Vector3d(sensor->ft_force[0], sensor->ft_force[1], sensor->ft_force[2]);
  in.ft_wrench.torque = Eigen::Vector3d(sensor->ft_torque[0], sensor->ft_torque[1], sensor->ft_torque[2]);
  for (size_t i = 0; i < 16; ++i) {
    in.tactile.taxels[i] = sensor->tactile[i];
  }
  in.sim_time_s = sensor->sim_time_s;
  return in;
}

void tactile_rt_step(TactileRtHandle* handle, const TactileRtSensorC* sensor, TactileRtOutputC* out) {
  if (!handle || !sensor || !out) {
    return;
  }
  const auto in = FromSensorC(sensor);
  const tactile_rt::ControllerOutput ctrl_out = handle->pipeline.Step(in);
  FillOutput(ctrl_out, handle->pipeline.last_observation(), out);
}

void tactile_rt_step_with_residual(
    TactileRtHandle* handle,
    const TactileRtSensorC* sensor,
    const double normalized_residual[6],
    TactileRtOutputC* out) {
  if (!handle || !sensor || !normalized_residual || !out) {
    return;
  }
  const auto in = FromSensorC(sensor);
  tactile_rt::ActionArray res{};
  for (size_t i = 0; i < 6; ++i) {
    res[i] = normalized_residual[i];
  }
  const tactile_rt::ControllerOutput ctrl_out = handle->pipeline.StepWithExternalResidual(in, res);
  FillOutput(ctrl_out, handle->pipeline.last_observation(), out);
}

}  // extern "C"
