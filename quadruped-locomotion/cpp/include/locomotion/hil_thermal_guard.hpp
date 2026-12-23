#pragma once

#include <array>

#include "locomotion/types.hpp"

namespace locomotion {

// Differentiator #3: Hardware-in-the-Loop (HIL) Actuator Thermal & Torque Protection.
// Tracks per-motor 2-node lumped RC winding/housing temperatures in real time at 500 Hz,
// applies smooth thermal derating above soft_limit_c, enforces velocity-dependent back-EMF
// torque envelopes, and bounds torque slew rate |d(tau)/dt| <= torque_rate_limit_nms.
class HilThermalGuard {
 public:
  explicit HilThermalGuard(const ThermalConfig& cfg = ThermalConfig{});

  void reset(float initial_temp_c = 25.0f);
  void set_config(const ThermalConfig& cfg) { cfg_ = cfg; }
  const ThermalConfig& config() const { return cfg_; }

  // Advances thermal model by dt (typically 0.002s) using actual/applied torque & joint speed,
  // and filters desired raw torques tau_raw into safe actuator torque commands tau_out.
  void filter_and_step(const std::array<float, NUM_JOINTS>& tau_raw,
                       const std::array<float, NUM_JOINTS>& dq,
                       float dt,
                       std::array<float, NUM_JOINTS>& tau_out,
                       ThermalDiagnostics& diag_out);

  const ThermalDiagnostics& diagnostics() const { return diag_; }

 private:
  ThermalConfig cfg_{};
  std::array<float, NUM_JOINTS> t_winding_{};
  std::array<float, NUM_JOINTS> t_housing_{};
  std::array<float, NUM_JOINTS> prev_tau_cmd_{};
  std::array<bool, NUM_JOINTS> hard_fault_{};
  ThermalDiagnostics diag_{};
};

}  // namespace locomotion
