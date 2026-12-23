#include "tactile_assembly_ros2/tactile_assembly_controller.hpp"

#include <pluginlib/class_list_macros.hpp>

namespace tactile_assembly_ros2 {

controller_interface::CallbackReturn TactileAssemblyController::on_init() {
  try {
    auto_declare<int>("task_mode", 0);
    auto_declare<std::string>("residual_weights_path", "");
    auto_declare<std::vector<double>>("stiffness_trans", {3600.0, 3600.0, 350.0});
    auto_declare<std::vector<double>>("stiffness_rot", {16.0, 16.0, 12.0});
    auto_declare<double>("max_force_n", 35.0);
    auto_declare<double>("max_torque_nm", 3.5);
    auto_declare<double>("nominal_preload_n", -0.8);
    auto_declare<bool>("enable_spiral_search", true);
    auto_declare<std::vector<std::string>>(
        "command_interfaces",
        {"wrist/force.x", "wrist/force.y", "wrist/force.z",
         "wrist/torque.x", "wrist/torque.y", "wrist/torque.z"});
    auto_declare<std::vector<std::string>>(
        "state_interfaces",
        {"wrist/position.x", "wrist/position.y", "wrist/position.z",
         "wrist/orientation.w", "wrist/orientation.x", "wrist/orientation.y", "wrist/orientation.z",
         "wrist/velocity.x", "wrist/velocity.y", "wrist/velocity.z",
         "wrist/angular_velocity.x", "wrist/angular_velocity.y", "wrist/angular_velocity.z",
         "ft_sensor/force.x", "ft_sensor/force.y", "ft_sensor/force.z",
         "ft_sensor/torque.x", "ft_sensor/torque.y", "ft_sensor/torque.z"});
  } catch (const std::exception& e) {
    RCLCPP_ERROR(get_node()->get_logger(), "on_init exception: %s", e.what());
    return controller_interface::CallbackReturn::ERROR;
  }
  return controller_interface::CallbackReturn::SUCCESS;
}

controller_interface::CallbackReturn TactileAssemblyController::on_configure(
    const rclcpp_lifecycle::State& /*previous_state*/) {
  const int task_mode = get_node()->get_parameter("task_mode").as_int();
  cfg_.task_mode = (task_mode == 1)
      ? tactile_rt::AssemblyTaskMode::kDdr5SnapFit
      : tactile_rt::AssemblyTaskMode::kUsbcBlind;

  const auto kp_t = get_node()->get_parameter("stiffness_trans").as_double_array();
  const auto kp_r = get_node()->get_parameter("stiffness_rot").as_double_array();
  if (kp_t.size() == 3) {
    cfg_.gains.stiffness_trans = Eigen::Vector3d(kp_t[0], kp_t[1], kp_t[2]);
  }
  if (kp_r.size() == 3) {
    cfg_.gains.stiffness_rot = Eigen::Vector3d(kp_r[0], kp_r[1], kp_r[2]);
  }
  cfg_.limits.max_force_n = get_node()->get_parameter("max_force_n").as_double();
  cfg_.limits.max_torque_nm = get_node()->get_parameter("max_torque_nm").as_double();
  cfg_.nominal_preload_n = get_node()->get_parameter("nominal_preload_n").as_double();
  cfg_.enable_spiral_search = get_node()->get_parameter("enable_spiral_search").as_bool();

  weights_path_ = get_node()->get_parameter("residual_weights_path").as_string();
  if (!weights_path_.empty()) {
    if (!pipeline_.LoadResidualPolicy(weights_path_)) {
      RCLCPP_WARN(get_node()->get_logger(), "Failed to load TRT1 policy weights: %s", weights_path_.c_str());
    }
  }
  pipeline_.Configure(cfg_);

  command_interface_names_ = get_node()->get_parameter("command_interfaces").as_string_array();
  state_interface_names_ = get_node()->get_parameter("state_interfaces").as_string_array();
  if (command_interface_names_.size() != 6 || state_interface_names_.size() != 19) {
    RCLCPP_ERROR(get_node()->get_logger(), "Expected 6 command interfaces and 19 state interfaces");
    return controller_interface::CallbackReturn::ERROR;
  }
  return controller_interface::CallbackReturn::SUCCESS;
}

controller_interface::InterfaceConfiguration TactileAssemblyController::command_interface_configuration() const {
  controller_interface::InterfaceConfiguration conf;
  conf.type = controller_interface::interface_configuration_type::INDIVIDUAL;
  conf.names = command_interface_names_;
  return conf;
}

controller_interface::InterfaceConfiguration TactileAssemblyController::state_interface_configuration() const {
  controller_interface::InterfaceConfiguration conf;
  conf.type = controller_interface::interface_configuration_type::INDIVIDUAL;
  conf.names = state_interface_names_;
  return conf;
}

controller_interface::CallbackReturn TactileAssemblyController::on_activate(
    const rclcpp_lifecycle::State& /*previous_state*/) {
  tactile_rt::Pose6D start_pose;
  start_pose.position = Eigen::Vector3d(
      state_interfaces_[0].get_value(),
      state_interfaces_[1].get_value(),
      state_interfaces_[2].get_value());
  start_pose.orientation = Eigen::Quaterniond(
      state_interfaces_[3].get_value(),
      state_interfaces_[4].get_value(),
      state_interfaces_[5].get_value(),
      state_interfaces_[6].get_value()).normalized();
  elapsed_s_ = 0.0;
  pipeline_.Reset(start_pose);
  return controller_interface::CallbackReturn::SUCCESS;
}

controller_interface::CallbackReturn TactileAssemblyController::on_deactivate(
    const rclcpp_lifecycle::State& /*previous_state*/) {
  for (size_t i = 0; i < command_interfaces_.size(); ++i) {
    command_interfaces_[i].set_value(0.0);
  }
  return controller_interface::CallbackReturn::SUCCESS;
}

controller_interface::return_type TactileAssemblyController::update(
    const rclcpp::Time& /*time*/,
    const rclcpp::Duration& period) {
  elapsed_s_ += period.seconds();

  tactile_rt::SensorInput sensor{};
  sensor.sim_time_s = elapsed_s_;
  sensor.ee_pose.position = Eigen::Vector3d(
      state_interfaces_[0].get_value(),
      state_interfaces_[1].get_value(),
      state_interfaces_[2].get_value());
  sensor.ee_pose.orientation = Eigen::Quaterniond(
      state_interfaces_[3].get_value(),
      state_interfaces_[4].get_value(),
      state_interfaces_[5].get_value(),
      state_interfaces_[6].get_value()).normalized();
  sensor.ee_twist.linear = Eigen::Vector3d(
      state_interfaces_[7].get_value(),
      state_interfaces_[8].get_value(),
      state_interfaces_[9].get_value());
  sensor.ee_twist.angular = Eigen::Vector3d(
      state_interfaces_[10].get_value(),
      state_interfaces_[11].get_value(),
      state_interfaces_[12].get_value());
  sensor.ft_wrench.force = Eigen::Vector3d(
      state_interfaces_[13].get_value(),
      state_interfaces_[14].get_value(),
      state_interfaces_[15].get_value());
  sensor.ft_wrench.torque = Eigen::Vector3d(
      state_interfaces_[16].get_value(),
      state_interfaces_[17].get_value(),
      state_interfaces_[18].get_value());

  const auto out = pipeline_.Step(sensor);
  command_interfaces_[0].set_value(out.command_wrench.force.x());
  command_interfaces_[1].set_value(out.command_wrench.force.y());
  command_interfaces_[2].set_value(out.command_wrench.force.z());
  command_interfaces_[3].set_value(out.command_wrench.torque.x());
  command_interfaces_[4].set_value(out.command_wrench.torque.y());
  command_interfaces_[5].set_value(out.command_wrench.torque.z());

  telemetry_ring_.TryPush(ControllerTelemetry{
      out.command_wrench.force.z(),
      sensor.ee_pose.position.z(),
      out.energy_tank_j,
      out.safety_clamped,
      out.latch_detected,
  });

  return controller_interface::return_type::OK;
}

}  // namespace tactile_assembly_ros2

PLUGINLIB_EXPORT_CLASS(
    tactile_assembly_ros2::TactileAssemblyController,
    controller_interface::ControllerInterface)
