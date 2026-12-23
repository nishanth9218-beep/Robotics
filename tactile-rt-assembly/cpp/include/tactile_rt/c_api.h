#pragma once

#ifdef __cplusplus
extern "C" {
#endif

typedef struct TactileRtHandle TactileRtHandle;

typedef struct {
  int task_mode;  // 0 = USB-C blind, 1 = DDR5 snap-fit
  double kp_trans[3];
  double kp_rot[3];
  double virtual_mass[3];
  double virtual_inertia[3];
  double damping_ratio;
  double max_force_n;
  double max_torque_nm;
  double max_residual_pos_m;
  double max_residual_rot_rad;
  double nominal_preload_n;
  double latch_peak_min_n;
  double latch_drop_delta_n;
  double dt_s;
  int policy_decimation;
  int enable_residual_policy;
  int enable_spiral_search;
} TactileRtConfigC;

typedef struct {
  double pos[3];
  double quat_wxyz[4];
  double vel_lin[3];
  double vel_ang[3];
  double ft_force[3];
  double ft_torque[3];
  double tactile[16];
  double sim_time_s;
} TactileRtSensorC;

typedef struct {
  double cmd_force[3];
  double cmd_torque[3];
  double target_pos[3];
  double target_quat_wxyz[4];
  double clamped_residual[6];
  double obs[66];
  double energy_tank_j;
  int safety_clamped;
  int latch_detected;
  int latch_phase;
} TactileRtOutputC;

TactileRtHandle* tactile_rt_create(const TactileRtConfigC* config);
void tactile_rt_destroy(TactileRtHandle* handle);
int tactile_rt_load_weights(TactileRtHandle* handle, const char* path);
void tactile_rt_reset(TactileRtHandle* handle, const double start_pos[3], const double start_quat_wxyz[4]);
void tactile_rt_step(TactileRtHandle* handle, const TactileRtSensorC* sensor, TactileRtOutputC* out);
void tactile_rt_step_with_residual(
    TactileRtHandle* handle,
    const TactileRtSensorC* sensor,
    const double normalized_residual[6],
    TactileRtOutputC* out);

#ifdef __cplusplus
}
#endif
