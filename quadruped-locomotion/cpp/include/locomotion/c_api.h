#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct LocoHandle LocoHandle;

typedef struct LocoState {
  float base_ang_vel[3];
  float projected_gravity[3];
  float base_lin_acc[3];
  float q[12];
  float dq[12];
  float tau_meas[12];
  float vel_cmd[3];
} LocoState;

typedef struct LocoCommand {
  float action[12];
  float q_target[12];
  float tau_raw[12];
  float tau_cmd[12];
  float rma_latent[8];
  float friction_est;
  float slope_x_est;
  float slope_y_est;
  float payload_kg_est;
  float height_map[99];
  float foot_pos_body[12];
  float foot_force_est[12];
  float contact_prob[4];
  float slip_ratio[4];
  float winding_temp_c[12];
  float max_winding_temp_c;
  uint8_t rate_clamped[12];
  uint8_t thermal_clamped[12];
  uint8_t emergency_fault;
  double inference_time_us;
} LocoCommand;

LocoHandle* loco_create(int policy_decimation);
void loco_destroy(LocoHandle* handle);
int loco_load_weights(LocoHandle* handle, const char* path);
void loco_reset(LocoHandle* handle, float initial_temp_c);
void loco_step(LocoHandle* handle, const LocoState* state, LocoCommand* out_cmd);

#ifdef __cplusplus
}
#endif
