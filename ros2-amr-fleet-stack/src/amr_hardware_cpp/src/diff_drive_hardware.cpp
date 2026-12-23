#include "amr_hardware_cpp/diff_drive_hardware.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <termios.h>
#include <unistd.h>

#include "hardware_interface/types/hardware_interface_type_values.hpp"
#include "pluginlib/class_list_macros.hpp"
#include "rclcpp/rclcpp.hpp"

namespace amr_hardware_cpp
{

hardware_interface::CallbackReturn DiffDriveSystemHardware::on_init(
  const hardware_interface::HardwareInfo & info)
{
  if (hardware_interface::SystemInterface::on_init(info) !=
      hardware_interface::CallbackReturn::SUCCESS)
  {
    return hardware_interface::CallbackReturn::ERROR;
  }

  auto get_param = [&](const std::string & key, const std::string & def) -> std::string {
    auto it = info_.hardware_parameters.find(key);
    return (it != info_.hardware_parameters.end()) ? it->second : def;
  };

  serial_port_ = get_param("serial_port", "loopback");
  baud_rate_ = std::stoi(get_param("baud_rate", "115200"));
  ticks_per_rev_ = std::stod(get_param("ticks_per_rev", "2048.0"));

  if (info_.joints.size() >= 2) {
    left_wheel_name_ = info_.joints[0].name;
    right_wheel_name_ = info_.joints[1].name;
  }

  return hardware_interface::CallbackReturn::SUCCESS;
}

std::vector<hardware_interface::StateInterface>
DiffDriveSystemHardware::export_state_interfaces()
{
  std::vector<hardware_interface::StateInterface> state_interfaces;
  state_interfaces.emplace_back(
    left_wheel_name_, hardware_interface::HW_IF_POSITION, &hw_pos_left_);
  state_interfaces.emplace_back(
    left_wheel_name_, hardware_interface::HW_IF_VELOCITY, &hw_vel_left_);
  state_interfaces.emplace_back(
    right_wheel_name_, hardware_interface::HW_IF_POSITION, &hw_pos_right_);
  state_interfaces.emplace_back(
    right_wheel_name_, hardware_interface::HW_IF_VELOCITY, &hw_vel_right_);
  return state_interfaces;
}

std::vector<hardware_interface::CommandInterface>
DiffDriveSystemHardware::export_command_interfaces()
{
  std::vector<hardware_interface::CommandInterface> command_interfaces;
  command_interfaces.emplace_back(
    left_wheel_name_, hardware_interface::HW_IF_VELOCITY, &hw_cmd_left_);
  command_interfaces.emplace_back(
    right_wheel_name_, hardware_interface::HW_IF_VELOCITY, &hw_cmd_right_);
  return command_interfaces;
}

bool DiffDriveSystemHardware::open_serial()
{
  if (serial_port_ == "loopback" || serial_port_.empty()) {
    return true;
  }
  serial_fd_ = ::open(serial_port_.c_str(), O_RDWR | O_NOCTTY | O_NONBLOCK);
  if (serial_fd_ < 0) {
    RCLCPP_ERROR(
      rclcpp::get_logger("DiffDriveSystemHardware"),
      "Failed to open serial port %s", serial_port_.c_str());
    return false;
  }

  struct termios tty {};
  if (::tcgetattr(serial_fd_, &tty) != 0) {
    close_serial();
    return false;
  }
  speed_t spd = (baud_rate_ >= 921600) ? B921600 : B115200;
  ::cfsetospeed(&tty, spd);
  ::cfsetispeed(&tty, spd);
  tty.c_cflag = (tty.c_cflag & ~CSIZE) | CS8 | CLOCAL | CREAD;
  tty.c_cflag &= ~(PARENB | CSTOPB);
  tty.c_lflag &= ~(ICANON | ECHO | ECHOE | ISIG);
  tty.c_iflag &= ~(IXON | IXOFF | IXANY);
  tty.c_oflag &= ~OPOST;
  ::tcsetattr(serial_fd_, TCSANOW, &tty);
  return true;
}

void DiffDriveSystemHardware::close_serial()
{
  if (serial_fd_ >= 0) {
    ::close(serial_fd_);
    serial_fd_ = -1;
  }
}

hardware_interface::CallbackReturn DiffDriveSystemHardware::on_activate(
  const rclcpp_lifecycle::State & /*previous_state*/)
{
  hw_cmd_left_ = 0.0;
  hw_cmd_right_ = 0.0;
  hw_vel_left_ = 0.0;
  hw_vel_right_ = 0.0;
  first_enc_read_ = true;

  if (!open_serial()) {
    return hardware_interface::CallbackReturn::ERROR;
  }
  RCLCPP_INFO(
    rclcpp::get_logger("DiffDriveSystemHardware"),
    "Activated C++ ros2_control hardware interface (%s)", serial_port_.c_str());
  return hardware_interface::CallbackReturn::SUCCESS;
}

hardware_interface::CallbackReturn DiffDriveSystemHardware::on_deactivate(
  const rclcpp_lifecycle::State & /*previous_state*/)
{
  hw_cmd_left_ = 0.0;
  hw_cmd_right_ = 0.0;
  if (serial_fd_ >= 0) {
    const char stop_cmd[] = "VEL 0.0000 0.0000\n";
    (void)::write(serial_fd_, stop_cmd, sizeof(stop_cmd) - 1);
  }
  close_serial();
  return hardware_interface::CallbackReturn::SUCCESS;
}

hardware_interface::return_type DiffDriveSystemHardware::read(
  const rclcpp::Time & /*time*/, const rclcpp::Duration & period)
{
  const double dt = period.seconds();
  if (dt <= 0.0) {
    return hardware_interface::return_type::OK;
  }

  // Loopback simulation mode when no physical UART MCU is connected
  if (serial_fd_ < 0) {
    hw_vel_left_ = hw_cmd_left_;
    hw_vel_right_ = hw_cmd_right_;
    hw_pos_left_ += hw_vel_left_ * dt;
    hw_pos_right_ += hw_vel_right_ * dt;
    return hardware_interface::return_type::OK;
  }

  char buf[256];
  ssize_t n = ::read(serial_fd_, buf, sizeof(buf) - 1);
  if (n > 0) {
    buf[n] = '\0';
    rx_buffer_.append(buf);
    std::size_t pos = 0;
    while ((pos = rx_buffer_.find('\n')) != std::string::npos) {
      std::string line = rx_buffer_.substr(0, pos);
      rx_buffer_.erase(0, pos + 1);
      long l_ticks = 0, r_ticks = 0;
      if (std::sscanf(line.c_str(), "ENC %ld %ld", &l_ticks, &r_ticks) == 2) {
        const double rad_per_tick = (2.0 * M_PI) / ticks_per_rev_;
        if (first_enc_read_) {
          prev_left_ticks_ = l_ticks;
          prev_right_ticks_ = r_ticks;
          first_enc_read_ = false;
        } else {
          const double dl = static_cast<double>(l_ticks - prev_left_ticks_) * rad_per_tick;
          const double dr = static_cast<double>(r_ticks - prev_right_ticks_) * rad_per_tick;
          prev_left_ticks_ = l_ticks;
          prev_right_ticks_ = r_ticks;
          hw_pos_left_ += dl;
          hw_pos_right_ += dr;
          hw_vel_left_ = dl / dt;
          hw_vel_right_ = dr / dt;
        }
      }
    }
  }

  return hardware_interface::return_type::OK;
}

hardware_interface::return_type DiffDriveSystemHardware::write(
  const rclcpp::Time & /*time*/, const rclcpp::Duration & /*period*/)
{
  if (serial_fd_ >= 0) {
    char cmd[64];
    int len = std::snprintf(cmd, sizeof(cmd), "VEL %.4f %.4f\n", hw_cmd_left_, hw_cmd_right_);
    if (len > 0) {
      (void)::write(serial_fd_, cmd, static_cast<std::size_t>(len));
    }
  }
  return hardware_interface::return_type::OK;
}

}  // namespace amr_hardware_cpp

PLUGINLIB_EXPORT_CLASS(
  amr_hardware_cpp::DiffDriveSystemHardware,
  hardware_interface::SystemInterface)
