#include "locomotion/hil_thermal_guard.hpp"

#include <algorithm>
#include <cmath>

namespace locomotion {

HilThermalGuard::HilThermalGuard(const ThermalConfig& cfg) : cfg_(cfg) {
  reset(cfg_.ambient_temp_c);
}

void HilThermalGuard::reset(float initial_temp_c) {
  t_winding_.fill(initial_temp_c);
  t_housing_.fill(initial_temp_c);
  prev_tau_cmd_.fill(0.0f);
  hard_fault_.fill(false);
  diag_.winding_temp_c.fill(initial_temp_c);
  diag_.housing_temp_c.fill(initial_temp_c);
  diag_.derate_scale.fill(1.0f);
  diag_.rate_clamped.fill(false);
  diag_.thermal_clamped.fill(false);
  diag_.emergency_fault = false;
  diag_.max_winding_temp_c = initial_temp_c;
}

void HilThermalGuard::filter_and_step(const std::array<float, NUM_JOINTS>& tau_raw,
                                      const std::array<float, NUM_JOINTS>& dq,
                                      float dt,
                                      std::array<float, NUM_JOINTS>& tau_out,
                                      ThermalDiagnostics& diag_out) {
  const float max_delta_tau = cfg_.torque_rate_limit_nms * dt;
  bool any_hard_fault = false;
  float max_tw = -273.15f;

  for (int i = 0; i < NUM_JOINTS; ++i) {
    const float tw = t_winding_[i];
    const float th = t_housing_[i];

    // Latch hard thermal fault with hysteresis (clears only when cooled <= soft_limit_c)
    if (tw >= cfg_.hard_limit_c) {
      hard_fault_[i] = true;
    } else if (hard_fault_[i] && tw <= cfg_.soft_limit_c) {
      hard_fault_[i] = false;
    }

    // 1. Smooth thermal derating factor in [derate_min_scale, 1.0]
    float derate = 1.0f;
    if (hard_fault_[i]) {
      derate = 0.0f;
      any_hard_fault = true;
    } else if (tw > cfg_.soft_limit_c) {
      const float span = std::max(1.0f, cfg_.hard_limit_c - cfg_.soft_limit_c);
      const float frac = std::clamp((tw - cfg_.soft_limit_c) / span, 0.0f, 1.0f);
      // Smooth cosine rolloff from 1.0 down to derate_min_scale
      const float smooth = 0.5f * (1.0f + std::cos(3.14159265f * frac));
      derate = cfg_.derate_min_scale + (1.0f - cfg_.derate_min_scale) * smooth;
    }

    // 2. Back-EMF velocity-dependent torque envelope + thermal derate
    const float tau_peak = MAX_TORQUE_NM[i];
    const float tau_emf = std::max(0.0f, tau_peak - cfg_.emf_slope_nm_per_rads * std::abs(dq[i]));
    const float tau_allowed = std::min(tau_peak * derate, tau_emf);

    float tau_clamped = std::clamp(tau_raw[i], -tau_allowed, tau_allowed);
    const bool thermal_limited = (derate < 0.999f) && (std::abs(tau_raw[i]) > tau_allowed);

    // 3. Torque slew-rate limiter (protects gearbox teeth & inverter current)
    if (hard_fault_[i]) {
      tau_clamped = std::clamp(-0.5f * dq[i], -2.0f, 2.0f);
    }

    const float delta = tau_clamped - prev_tau_cmd_[i];
    bool rate_limited = false;
    const float eff_max_delta = hard_fault_[i] ? (2.0f * max_delta_tau) : max_delta_tau;
    if (delta > eff_max_delta) {
      tau_clamped = prev_tau_cmd_[i] + eff_max_delta;
      rate_limited = true;
    } else if (delta < -eff_max_delta) {
      tau_clamped = prev_tau_cmd_[i] - eff_max_delta;
      rate_limited = true;
    }

    tau_out[i] = tau_clamped;
    prev_tau_cmd_[i] = tau_clamped;

    // 4. Advance 2-node lumped RC thermal model using commanded torque
    const float current_rms = tau_clamped / std::max(1e-3f, cfg_.kt_nm_per_amp);
    const float r_winding = cfg_.r_phase_25c_ohm *
                            (1.0f + cfg_.copper_alpha * (tw - 25.0f));
    const float p_copper = current_rms * current_rms * r_winding;
    const float p_core = cfg_.core_loss_coeff * std::abs(dq[i]) * std::abs(tau_clamped);
    const float p_total = p_copper + p_core;

    const float q_wh = (tw - th) / cfg_.r_wh_k_per_w;
    const float q_ha = (th - cfg_.ambient_temp_c) / cfg_.r_ha_k_per_w;

    const float tw_next = tw + (dt / cfg_.c_winding_j_per_k) * (p_total - q_wh);
    const float th_next = th + (dt / cfg_.c_housing_j_per_k) * (q_wh - q_ha);

    t_winding_[i] = tw_next;
    t_housing_[i] = th_next;

    diag_.winding_temp_c[i] = tw_next;
    diag_.housing_temp_c[i] = th_next;
    diag_.derate_scale[i] = derate;
    diag_.rate_clamped[i] = rate_limited;
    diag_.thermal_clamped[i] = thermal_limited;
    if (tw_next > max_tw) {
      max_tw = tw_next;
    }
  }

  diag_.emergency_fault = any_hard_fault;
  diag_.max_winding_temp_c = max_tw;
  diag_out = diag_;
}

}  // namespace locomotion
