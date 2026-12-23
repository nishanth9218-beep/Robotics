"""Launch C++ ros2_control Cartesian bridge + ONNX VLA policy node."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description() -> LaunchDescription:
    onnx_arg = DeclareLaunchArgument(
        "onnx_path",
        default_value="/ws/vla_arm/checkpoints/vla_policy.onnx",
        description="Path to exported ONNX PointCloudVLA model.",
    )
    use_moveit_arg = DeclareLaunchArgument(
        "use_moveit",
        default_value="false",
        description="Enable MoveIt 2 MoveGroupInterface trajectory execution.",
    )

    bridge_node = Node(
        package="vla_arm_control",
        executable="vla_cartesian_bridge",
        name="vla_cartesian_bridge",
        output="screen",
        parameters=[
            {
                "control_rate_hz": 50.0,
                "max_joint_step_rad": 0.12,
                "watchdog_ms": 350,
                "use_moveit": LaunchConfiguration("use_moveit"),
            }
        ],
    )

    policy_node = Node(
        package="vla_arm_control",
        executable="vla_ros_node.py",
        name="vla_ros_node",
        output="screen",
        parameters=[
            {
                "onnx_path": LaunchConfiguration("onnx_path"),
                "policy_rate_hz": 30.0,
            }
        ],
    )

    return LaunchDescription([onnx_arg, use_moveit_arg, bridge_node, policy_node])
