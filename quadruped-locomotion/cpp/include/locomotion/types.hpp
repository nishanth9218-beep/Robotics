#pragma once

#include <array>
#include <cstdint>

namespace locomotion {

inline constexpr int NUM_LEGS = 4;
inline constexpr int JOINTS_PER_LEG = 3;
inline constexpr int NUM_JOINTS = NUM_LEGS * JOINTS_PER_LEG;  // 12

inline constexpr float CONTROL_HZ = 500.0f;
inline constexpr float CONTROL_DT = 1.0f / CONTROL_HZ;  // 0.002 s
inline constexpr int HISTORY_LEN = 25;                  // 50 ms @ 500 Hz
inline constexpr int HIST_FEAT_DIM = 57;
inline constexpr int BASE_OBS_DIM = 45;
inline constexpr int RMA_LATENT_DIM = 8;
inline constexpr int RMA_AUX_DIM = 4;  // [friction, slope_x, slope_y, payload_kg]
inline constexpr int KIN_FEAT_DIM = 24;
inline constexpr int HEIGHT_MAP_NX = 11;
inline constexpr int HEIGHT_MAP_NY = 9;
inline constexpr int HEIGHT_MAP_DIM = HEIGHT_MAP_NX * HEIGHT_MAP_NY;  // 99
inline constexpr int TERRAIN_LATENT_DIM = 16;
inline constexpr int ACTOR_INPUT_DIM = BASE_OBS_DIM + RMA_LATENT_DIM + TERRAIN_LATENT_DIM;  // 69

// Joint order: FR(hip, thigh, knee), FL(...), RR(...), RL(...)
inline constexpr std::array<float, NUM_JOINTS> DEFAULT_JOINT_POS = {
    0.0f, 0.75f, -1.50f,
    0.0f, 0.75f, -1.50f,
    0.0f, 0.75f, -1.50f,
    0.0f, 0.75f, -1.50f,
};

inline constexpr std::array<float, NUM_JOINTS> DEFAULT_KP = {
    40.0f, 45.0f, 45.0f,
    40.0f, 45.0f, 45.0f,
    40.0f, 45.0f, 45.0f,
    40.0f, 45.0f, 45.0f,
};

inline constexpr std::array<float, NUM_JOINTS> DEFAULT_KD = {
    1.0f, 1.2f, 1.2f,
    1.0f, 1.2f, 1.2f,
    1.0f, 1.2f, 1.2f,
    1.0f, 1.2f, 1.2f,
};

inline constexpr std::array<float, NUM_JOINTS> MAX_TORQUE_NM = {
    28.0f, 35.0f, 42.0f,
    28.0f, 35.0f, 42.0f,
    28.0f, 35.0f, 42.0f,
    28.0f, 35.0f, 42.0f,
};

inline constexpr float ACTION_SCALE = 0.35f;

// Leg geometry matching assets/quadruped_12dof.xml
inline constexpr std::array<float, NUM_LEGS> HIP_X = {0.190f, 0.190f, -0.190f, -0.190f};
inline constexpr std::array<float, NUM_LEGS> HIP_Y = {-0.055f, 0.055f, -0.055f, 0.055f};
inline constexpr std::array<float, NUM_LEGS> THIGH_Y_OFFSET = {-0.082f, 0.082f, -0.082f, 0.082f};
inline constexpr float L_THIGH = 0.210f;
inline constexpr float L_CALF = 0.210f;

struct RobotState {
  std::array<float, 3> base_ang_vel{};      // body frame (rad/s)
  std::array<float, 3> projected_gravity{}; // unit gravity in body frame
  std::array<float, 3> base_lin_acc{};      // body IMU accel (m/s^2)
  std::array<float, NUM_JOINTS> q{};        // joint angles (rad)
  std::array<float, NUM_JOINTS> dq{};       // joint velocities (rad/s)
  std::array<float, NUM_JOINTS> tau_meas{}; // measured/estimated joint torques (Nm)
  std::array<float, 3> vel_cmd{};           // desired [vx, vy, wz]
};

struct RMAEstimate {
  std::array<float, RMA_LATENT_DIM> latent{};
  float friction_est = 0.85f;
  float slope_x_est = 0.0f;
  float slope_y_est = 0.0f;
  float payload_kg_est = 0.0f;
};

struct TerrainEstimate {
  std::array<float, HEIGHT_MAP_DIM> height_map{};         // 11x9 body-centric local grid (m)
  std::array<float, TERRAIN_LATENT_DIM> terrain_latent{}; // bottleneck embedding for actor
  std::array<float, NUM_LEGS * 3> foot_pos_body{};        // FK foot positions in body frame
  std::array<float, NUM_LEGS * 3> foot_force_est{};       // Estimated GRF [Fx, Fy, Fz] (N)
  std::array<float, NUM_LEGS> contact_prob{};             // [0, 1] contact confidence
  std::array<float, NUM_LEGS> slip_ratio{};               // tangential/normal force ratio
};

struct ThermalConfig {
  float ambient_temp_c = 25.0f;
  float soft_limit_c = 95.0f;
  float hard_limit_c = 120.0f;
  float derate_min_scale = 0.25f;
  float torque_rate_limit_nms = 650.0f;  // max |d(tau)/dt| (Nm/s) => 1.3 Nm per 2 ms tick
  float kt_nm_per_amp = 0.115f;          // motor torque constant (after gearbox reflection)
  float r_phase_25c_ohm = 0.14f;         // effective winding resistance at 25C
  float copper_alpha = 0.00393f;         // copper resistivity temperature coeff (1/K)
  float c_winding_j_per_k = 18.0f;       // winding thermal capacitance (J/K)
  float c_housing_j_per_k = 110.0f;      // housing thermal capacitance (J/K)
  float r_wh_k_per_w = 0.55f;            // winding-to-housing thermal resistance (K/W)
  float r_ha_k_per_w = 1.45f;            // housing-to-ambient thermal resistance (K/W)
  float core_loss_coeff = 0.015f;        // speed-dependent iron/friction loss factor
  float emf_slope_nm_per_rads = 0.85f;   // high-speed back-EMF torque envelope slope
};

struct ThermalDiagnostics {
  std::array<float, NUM_JOINTS> winding_temp_c{};
  std::array<float, NUM_JOINTS> housing_temp_c{};
  std::array<float, NUM_JOINTS> derate_scale{};
  std::array<bool, NUM_JOINTS> rate_clamped{};
  std::array<bool, NUM_JOINTS> thermal_clamped{};
  bool emergency_fault = false;
  float max_winding_temp_c = 25.0f;
};

struct PolicyCommand {
  std::array<float, NUM_JOINTS> action{};          // raw policy output [-1..1]-ish
  std::array<float, NUM_JOINTS> q_target{};        // desired joint angles (rad)
  std::array<float, NUM_JOINTS> tau_raw{};         // unconstrained PD torque (Nm)
  std::array<float, NUM_JOINTS> tau_cmd{};         // HIL-protected torque command (Nm)
  RMAEstimate rma{};
  TerrainEstimate terrain{};
  ThermalDiagnostics thermal{};
  double inference_time_us = 0.0;
};

}  // namespace locomotion
