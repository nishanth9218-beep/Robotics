#pragma once

#include <array>
#include <memory>
#include <string>
#include <vector>

#include <controller_interface/controller_interface.hpp>
#include <rclcpp/rclcpp.hpp>
#include <rclcpp_lifecycle/state.hpp>

#include "tactile_rt/insertion_pipeline.hpp"
#include "tactile_rt/spsc_ring_buffer.hpp"

namespace tactile_assembly_ros2 {

struct ControllerTelemetry {
  double fz_n{0.0};
  double z_m{0.0};
  double energy_tank_j{0.0};
  bool safety_clamped{false};
  bool latch_detected{false};
};

/// Real-time ros2_control ControllerInterface plugin wrapping tactile_rt::InsertionPipeline.
/// Designed to run inside controller_manager's 1 kHz SCHED_FIFO PREEMPT_RT loop with zero allocations.
class TactileAssemblyController : public controller_interface::ControllerInterface {
 public:
  TactileAssemblyController() = default;

  controller_interface::InterfaceConfiguration command_interface_configuration() const override;
  controller_interface::InterfaceConfiguration state_interface_configuration() const override;

  controller_interface::CallbackReturn on_init() override;
  controller_interface::CallbackReturn on_configure(const rclcpp_lifecycle::State& previous_state) override;
  controller_interface::CallbackReturn on_activate(const rclcpp_lifecycle::State& previous_state) override;
  controller_interface::CallbackReturn on_deactivate(const rclcpp_lifecycle::State& previous_state) override;

  controller_interface::return_type update(
      const rclcpp::Time& time,
      const rclcpp::Duration& period) override;

 private:
  tactile_rt::InsertionPipeline pipeline_;
  tactile_rt::PipelineConfig cfg_{};
  tactile_rt::SpscRingBuffer<ControllerTelemetry, 1024> telemetry_ring_;

  std::vector<std::string> command_interface_names_;
  std::vector<std::string> state_interface_names_;
  std::string weights_path_;
  double elapsed_s_{0.0};
};

}  // namespace tactile_assembly_ros2
