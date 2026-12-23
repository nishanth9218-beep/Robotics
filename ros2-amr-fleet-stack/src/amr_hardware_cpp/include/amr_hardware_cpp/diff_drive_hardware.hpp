#ifndef AMR_HARDWARE_CPP__DIFF_DRIVE_HARDWARE_HPP_
#define AMR_HARDWARE_CPP__DIFF_DRIVE_HARDWARE_HPP_

#include <string>
#include <vector>

#include "hardware_interface/handle.hpp"
#include "hardware_interface/hardware_info.hpp"
#include "hardware_interface/system_interface.hpp"
#include "hardware_interface/types/hardware_interface_return_values.hpp"
#include "rclcpp/macros.hpp"
#include "rclcpp_lifecycle/state.hpp"

namespace amr_hardware_cpp
{

class DiffDriveSystemHardware : public hardware_interface::SystemInterface
{
public:
  RCLCPP_SHARED_PTR_DEFINITIONS(DiffDriveSystemHardware)

  hardware_interface::CallbackReturn on_init(
    const hardware_interface::HardwareInfo & info) override;

  std::vector<hardware_interface::StateInterface> export_state_interfaces() override;
  std::vector<hardware_interface::CommandInterface> export_command_interfaces() override;

  hardware_interface::CallbackReturn on_activate(
    const rclcpp_lifecycle::State & previous_state) override;

  hardware_interface::CallbackReturn on_deactivate(
    const rclcpp_lifecycle::State & previous_state) override;

  hardware_interface::return_type read(
    const rclcpp::Time & time, const rclcpp::Duration & period) override;

  hardware_interface::return_type write(
    const rclcpp::Time & time, const rclcpp::Duration & period) override;

private:
  bool open_serial();
  void close_serial();

  std::string left_wheel_name_{"left_wheel_joint"};
  std::string right_wheel_name_{"right_wheel_joint"};
  std::string serial_port_{"loopback"};
  int baud_rate_{115200};
  double ticks_per_rev_{2048.0};
  int serial_fd_{-1};

  double hw_cmd_left_{0.0};
  double hw_cmd_right_{0.0};
  double hw_pos_left_{0.0};
  double hw_pos_right_{0.0};
  double hw_vel_left_{0.0};
  double hw_vel_right_{0.0};
  long prev_left_ticks_{0};
  long prev_right_ticks_{0};
  bool first_enc_read_{true};
  std::string rx_buffer_;
};

}  // namespace amr_hardware_cpp

#endif  // AMR_HARDWARE_CPP__DIFF_DRIVE_HARDWARE_HPP_
