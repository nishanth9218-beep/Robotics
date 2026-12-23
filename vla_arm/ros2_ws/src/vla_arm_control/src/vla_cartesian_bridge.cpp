// C++20 ROS 2 Jazzy bridge converting VLA SE(3)+gripper targets to ros2_control
// JointTrajectoryController and GripperCommand outputs (with optional MoveIt 2).

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <memory>
#include <string>
#include <vector>

#include <Eigen/Dense>
#include <control_msgs/action/gripper_command.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <rclcpp/rclcpp.hpp>
#include <rclcpp_action/rclcpp_action.hpp>
#include <sensor_msgs/msg/joint_state.hpp>
#include <std_msgs/msg/float64.hpp>
#include <trajectory_msgs/msg/joint_trajectory.hpp>

#ifdef HAVE_MOVEIT2
#include <moveit/move_group_interface/move_group_interface.hpp>
#endif

namespace vla_arm_control {

struct ArmKinematics6Dof {
  // Link lengths matching vla_arm/scene_builder.py (meters)
  double d1{0.160};   // base + turret height to J2
  double a2{0.340};   // upper arm
  double a3{0.300};   // forearm
  double d_wrist{0.190};  // link_4 (0.055) + link_5 (0.045) + grasp_site (0.090)

  std::array<double, 6> q_min{-3.14159, -1.65, -2.35, -2.60, -2.20, -3.14159};
  std::array<double, 6> q_max{3.14159, 2.05, 2.35, 2.60, 2.20, 3.14159};

  Eigen::Isometry3d forwardKinematics(const Eigen::Matrix<double, 6, 1>& q) const {
    Eigen::Isometry3d T = Eigen::Isometry3d::Identity();
    T.translate(Eigen::Vector3d(0.0, 0.0, 0.080));
    T.rotate(Eigen::AngleAxisd(q(0), Eigen::Vector3d::UnitZ()));
    T.translate(Eigen::Vector3d(0.0, 0.0, 0.080));
    T.rotate(Eigen::AngleAxisd(q(1), Eigen::Vector3d::UnitY()));
    T.translate(Eigen::Vector3d(0.0, 0.0, a2));
    T.rotate(Eigen::AngleAxisd(q(2), Eigen::Vector3d::UnitY()));
    T.translate(Eigen::Vector3d(0.0, 0.0, a3));
    T.rotate(Eigen::AngleAxisd(q(3), Eigen::Vector3d::UnitY()));
    T.translate(Eigen::Vector3d(0.0, 0.0, 0.055));
    T.rotate(Eigen::AngleAxisd(q(4), Eigen::Vector3d::UnitX()));
    T.translate(Eigen::Vector3d(0.0, 0.0, 0.045));
    T.rotate(Eigen::AngleAxisd(q(5), Eigen::Vector3d::UnitZ()));
    T.translate(Eigen::Vector3d(0.0, 0.0, 0.090));
    return T;
  }

  Eigen::Matrix<double, 6, 6> numericalJacobian(const Eigen::Matrix<double, 6, 1>& q) const {
    constexpr double eps = 1e-6;
    Eigen::Matrix<double, 6, 6> J;
    const Eigen::Isometry3d T0 = forwardKinematics(q);
    const Eigen::Vector3d p0 = T0.translation();
    const Eigen::Matrix3d R0 = T0.linear();

    for (int i = 0; i < 6; ++i) {
      Eigen::Matrix<double, 6, 1> qp = q;
      qp(i) += eps;
      const Eigen::Isometry3d Tp = forwardKinematics(qp);
      J.block<3, 1>(0, i) = (Tp.translation() - p0) / eps;
      Eigen::AngleAxisd dR(Tp.linear() * R0.transpose());
      J.block<3, 1>(3, i) = (dR.axis() * dR.angle()) / eps;
    }
    return J;
  }

  bool solveDlsIk(
      const Eigen::Vector3d& target_pos,
      const Eigen::Matrix3d& target_rot,
      const Eigen::Matrix<double, 6, 1>& q_seed,
      Eigen::Matrix<double, 6, 1>& q_out) const {
    Eigen::Matrix<double, 6, 1> q = q_seed;
    const Eigen::Matrix<double, 6, 6> I6 = Eigen::Matrix<double, 6, 6>::Identity();
    constexpr double lambda2 = 1e-4;

    for (int it = 0; it < 60; ++it) {
      const Eigen::Isometry3d T = forwardKinematics(q);
      const Eigen::Vector3d ep = target_pos - T.translation();
      const Eigen::AngleAxisd dR(target_rot * T.linear().transpose());
      const Eigen::Vector3d er = dR.axis() * dR.angle();

      if (ep.norm() < 1.5e-3 && er.norm() < 2.0e-2) {
        q_out = q;
        return true;
      }
      Eigen::Matrix<double, 6, 1> err;
      err << ep, 0.65 * er;
      const auto J = numericalJacobian(q);
      const Eigen::Matrix<double, 6, 6> JJt = J * J.transpose() + lambda2 * I6;
      Eigen::Matrix<double, 6, 1> dq = 0.7 * J.transpose() * JJt.ldlt().solve(err);
      const double max_step = dq.cwiseAbs().maxCoeff();
      if (max_step > 0.25) dq *= (0.25 / max_step);

      q += dq;
      for (int j = 0; j < 6; ++j) {
        q(j) = std::clamp(q(j), q_min[j], q_max[j]);
      }
    }
    q_out = q;
    return false;
  }
};

class VlaCartesianBridge : public rclcpp::Node {
 public:
  VlaCartesianBridge() : Node("vla_cartesian_bridge") {
    joint_names_ = declare_parameter<std::vector<std::string>>(
        "joint_names",
        {"joint_1_waist", "joint_2_shoulder", "joint_3_elbow",
         "joint_4_wrist_pitch", "joint_5_wrist_roll", "joint_6_flange_yaw"});
    control_rate_hz_ = declare_parameter<double>("control_rate_hz", 50.0);
    max_joint_step_rad_ = declare_parameter<double>("max_joint_step_rad", 0.12);
    watchdog_ms_ = declare_parameter<int>("watchdog_ms", 350);
    use_moveit_ = declare_parameter<bool>("use_moveit", false);

    q_current_ << 0.0, -0.4207, 1.9279, 1.6341, 0.0, 0.0;
    last_cmd_time_ = now();

    joint_state_sub_ = create_subscription<sensor_msgs::msg::JointState>(
        "/joint_states", rclcpp::SensorDataQoS(),
        [this](const sensor_msgs::msg::JointState::SharedPtr msg) { onJointState(msg); });

    pose_sub_ = create_subscription<geometry_msgs::msg::PoseStamped>(
        "/vla/target_ee_pose", 10,
        [this](const geometry_msgs::msg::PoseStamped::SharedPtr msg) { onTargetPose(msg); });

    grip_sub_ = create_subscription<std_msgs::msg::Float64>(
        "/vla/target_gripper", 10,
        [this](const std_msgs::msg::Float64::SharedPtr msg) { onTargetGripper(msg); });

    traj_pub_ = create_publisher<trajectory_msgs::msg::JointTrajectory>(
        "/arm_controller/joint_trajectory", 10);

    grip_client_ = rclcpp_action::create_client<control_msgs::action::GripperCommand>(
        this, "/gripper_controller/gripper_cmd");

    auto period = std::chrono::duration<double>(1.0 / control_rate_hz_);
    timer_ = create_wall_timer(
        std::chrono::duration_cast<std::chrono::nanoseconds>(period),
        [this]() { controlTick(); });

    RCLCPP_INFO(get_logger(), "VLA C++ ros2_control bridge active at %.1f Hz (use_moveit=%d)",
                control_rate_hz_, static_cast<int>(use_moveit_));
  }

 private:
  void onJointState(const sensor_msgs::msg::JointState::SharedPtr& msg) {
    for (size_t i = 0; i < msg->name.size(); ++i) {
      for (size_t j = 0; j < 6 && j < joint_names_.size(); ++j) {
        if (msg->name[i] == joint_names_[j] && i < msg->position.size()) {
          q_current_(static_cast<Eigen::Index>(j)) = msg->position[i];
        }
      }
    }
    has_joint_state_ = true;
  }

  void onTargetPose(const geometry_msgs::msg::PoseStamped::SharedPtr& msg) {
    target_pos_ << msg->pose.position.x, msg->pose.position.y, msg->pose.position.z;
    Eigen::Quaterniond quat(msg->pose.orientation.w, msg->pose.orientation.x,
                            msg->pose.orientation.y, msg->pose.orientation.z);
    target_rot_ = quat.normalized().toRotationMatrix();
    has_target_ = true;
    last_cmd_time_ = now();
  }

  void onTargetGripper(const std_msgs::msg::Float64::SharedPtr& msg) {
    const double grip_norm = std::clamp(msg->data, 0.0, 1.0);
    const double target_pos = 0.002 + grip_norm * 0.036;
    if (std::abs(target_pos - last_grip_pos_) > 0.004 && grip_client_->action_server_is_ready()) {
      control_msgs::action::GripperCommand::Goal goal;
      goal.command.position = target_pos;
      goal.command.max_effort = 35.0;
      grip_client_->async_send_goal(goal);
      last_grip_pos_ = target_pos;
    }
  }

  void controlTick() {
    if (!has_target_) return;
    const auto elapsed_ms = (now() - last_cmd_time_).nanoseconds() / 1'000'000;
    if (elapsed_ms > watchdog_ms_) return;  // Watchdog hold on stale commands

    Eigen::Matrix<double, 6, 1> q_goal;
    if (!kin_.solveDlsIk(target_pos_, target_rot_, q_current_, q_goal)) {
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000, "IK near workspace boundary; clamping");
    }

    // Smooth per-tick rate limiting for physical robot safety
    Eigen::Matrix<double, 6, 1> delta = q_goal - q_current_;
    const double max_d = delta.cwiseAbs().maxCoeff();
    if (max_d > max_joint_step_rad_) {
      q_goal = q_current_ + delta * (max_joint_step_rad_ / max_d);
    }

#ifdef HAVE_MOVEIT2
    if (use_moveit_) {
      if (!move_group_) {
        move_group_ = std::make_shared<moveit::planning_interface::MoveGroupInterface>(
            shared_from_this(), "manipulator");
      }
      std::vector<double> joints(q_goal.data(), q_goal.data() + 6);
      move_group_->setJointValueTarget(joints);
      move_group_->asyncMove();
      return;
    }
#endif

    trajectory_msgs::msg::JointTrajectory traj;
    traj.header.stamp = now();
    traj.joint_names = joint_names_;
    trajectory_msgs::msg::JointTrajectoryPoint pt;
    pt.positions.assign(q_goal.data(), q_goal.data() + 6);
    pt.time_from_start = rclcpp::Duration::from_seconds(1.0 / control_rate_hz_);
    traj.points.push_back(std::move(pt));
    traj_pub_->publish(traj);
  }

  ArmKinematics6Dof kin_;
  std::vector<std::string> joint_names_;
  double control_rate_hz_{50.0};
  double max_joint_step_rad_{0.12};
  int watchdog_ms_{350};
  bool use_moveit_{false};

  Eigen::Matrix<double, 6, 1> q_current_;
  Eigen::Vector3d target_pos_{0.16, 0.0, 0.30};
  Eigen::Matrix3d target_rot_{Eigen::Matrix3d::Identity()};
  bool has_joint_state_{false};
  bool has_target_{false};
  double last_grip_pos_{0.038};
  rclcpp::Time last_cmd_time_;

  rclcpp::Subscription<sensor_msgs::msg::JointState>::SharedPtr joint_state_sub_;
  rclcpp::Subscription<geometry_msgs::msg::PoseStamped>::SharedPtr pose_sub_;
  rclcpp::Subscription<std_msgs::msg::Float64>::SharedPtr grip_sub_;
  rclcpp::Publisher<trajectory_msgs::msg::JointTrajectory>::SharedPtr traj_pub_;
  rclcpp_action::Client<control_msgs::action::GripperCommand>::SharedPtr grip_client_;
  rclcpp::TimerBase::SharedPtr timer_;
#ifdef HAVE_MOVEIT2
  std::shared_ptr<moveit::planning_interface::MoveGroupInterface> move_group_;
#endif
};

}  // namespace vla_arm_control

int main(int argc, char** argv) {
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<vla_arm_control::VlaCartesianBridge>());
  rclcpp::shutdown();
  return 0;
}
